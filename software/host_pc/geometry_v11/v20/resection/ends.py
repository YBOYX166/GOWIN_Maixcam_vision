"""Optical and range change points on the extension of a vertical panel.

Samples on a carton side are measured along an actual, tilted 3-D line.
The corresponding left and right coordinates are projected from the
same point at every height. The FPGA depth remains the only range channel.
"""

from dataclasses import dataclass

import numpy as np

from ... import panels, measure
from ...joint import lines
from ...panels import need


@dataclass(frozen=True)
class Side:
    index: int
    bit: int
    sign: float
    samples: np.ndarray
    offset: np.ndarray
    length: float
    corners: np.ndarray
    normal: np.ndarray
    rho: float

    def shift(self, du):
        return float(np.interp(du, self.samples, self.offset))

    def plane(self, uv, cam):
        ray = panels.rays(uv.reshape(-1, 2), cam).reshape(*uv.shape[:-1], 3)
        return (ray @ self.normal) * (cam["fx"] * cam["baseline_mm"] / self.rho) + cam["d_cx"]


def side(cam, vertices, index, radius=18.0):
    """A displacement is in pixels normal to the projected upright at its midpoint."""
    v = np.asarray(vertices, float)
    axes, spans = lines.basis(v)
    front = lines.facing(v, cam)
    need(index in (1, 2) and np.all(front[:, 1:].sum(0) == 1), "needs_two_faces")
    near = sum((1 << i) for i in (1, 2) if front[1, i])
    bit = 1 << index
    j = near ^ bit
    end = v[[j, j + 1]]
    center = end.mean(0)
    uv = lines.projection(v, cam)
    edge = uv[:, j + 1] - uv[:, j]
    tang = uv[:, j] - uv[:, near]
    norm = np.linalg.norm(edge, axis=1)
    need(norm.min() > 14.0, "short_upright")
    n = edge[:, [1, 0]] * [-1.0, 1.0] / norm[:, None]
    w = np.einsum("ij,ij->i", n, tang)
    n *= np.sign(w[:, None])
    width = float(np.abs(w).min())
    need(width > 12.0, "grazing_wall")
    # Moving this edge along its own wall cannot translate the centre fold.
    slope = axes[index]
    sign = 1.0 if (j & bit) else -1.0
    step = sign * slope
    ray = center[:2] / center[2]
    grad = ((step[:2] - ray * step[2]) * [cam["fx"], cam["fy"]]) @ n[0]
    search = np.arange(-radius - 2.0, radius + 2.001, 0.25)
    denom = grad - search * step[2]
    need(denom.min() > 2.0, "vanishing_side")
    offset = search * center[2] / denom
    normal = axes[3 - index]
    rho = float(normal @ end[0])
    need(abs(rho) > 0.25, "grazing_plane")
    # A small span is measured through a few pixels; do not let a search
    # clip, reverse or absorb the central fold.
    return Side(
        index, bit, sign, search, offset, width, end[:, None, :] + offset[:, None] * step, normal, rho
    )


def evidence(cam, ev, wall, t=None):
    t = (np.arange(61)[:, None, None] + 0.5) / 61 * 0.76 + 0.12 if t is None else t[:, None, None]
    world = wall.corners[0] + (wall.corners[1] - wall.corners[0]) * t
    points = lines.projection(world, cam)
    h, w = ev.med[0].shape
    valid = ((points >= 2.0) & (points < [w - 3.0, h - 3.0])).all(axis=(0, 3))
    # The integer sample addresses, NOT an interpolated disparity, must
    # match the face plane. A failed correspondence is censored.
    loc = np.rint(points[0]).astype(np.int32)
    u, v = loc.transpose(2, 0, 1)
    pred = wall.plane(loc, cam)
    v, u = v.clip(0, h - 1), u.clip(0, w - 1)
    good = ev.pairs[1:, v, u] & valid[None] & (pred[None] >= 1.0 / 64) & (pred[None] < 96.0)
    delta = ev.med[1:, v, u] / 64.0 - pred
    same = (abs(delta) <= 0.5) & good
    behind = (delta < -0.5) & good
    closer = (delta > 0.5) & good
    signal = np.array(
        [
            lines.sample(image.astype("f", copy=False), p)
            for image, p in zip(ev.eyes, points, strict=True)
        ]
    )
    # Compare the texture along the upright. Flat or clipped regions may
    # have a range witness without a usable texture witness.
    grad = signal[:, :, 8:] - signal[:, :, :-8]
    valid = valid[:, :-8] & valid[:, 8:]
    g = np.minimum(abs(grad[0]), abs(grad[1])) * (grad[0] * grad[1] > 0.0) * valid
    credit = np.clip(g / 20.0, 0.0, 1.0)
    score = credit.mean(0)
    sign = np.maximum((credit * (grad[0] > 0.0)).mean(0), (credit * (grad[0] < 0.0)).mean(0))
    return dict(
        x=wall.samples[4:-4],
        gradient=score,
        polarity=sign,
        credit=credit,
        near=same.mean(1)[:, 4:-4],
        far=behind.mean(1)[:, 4:-4],
        front=closer.mean(1)[:, 4:-4],
    )


def profile(x, gradient, polarity, near, far, front, credit):
    """Positive range support must diminish at a binocular optical step.

    Compare three-pixel ribbons on either side. Nearby disparity codes
    are correlated. Each temporal half votes as a single observation.
    The seven image bands are a coverage test, not an observation count.
    """
    strength = np.sqrt(gradient * polarity)

    def pool(field, low, high):
        index = ((x[None, :] - x[:, None]) >= low) & ((x[None, :] - x[:, None]) < high)
        return field @ index.T / index.sum(1).clip(min=1)

    before = pool(near, -4.0, -1.0)
    after = pool(near, 1.25, 4.25)
    far_out = pool(far, 5.50, 9.50)
    occluder = pool(front, 0.75, 3.75)
    persistence = pool(near, 2.5, 5.5)
    drop = np.minimum(before - after, before - persistence)
    whole = before.min(0)
    # An occluding object that moves across an edge or a near-depth
    # plateau after the proposed end both prevent extrapolation.
    outer = after.max(0)
    cliff = drop.min(0)
    quality = strength * whole * np.maximum(0.0, cliff) ** 0.5
    spans = np.array([np.max(credit[a], axis=0) for a in np.array_split(np.arange(len(credit)), 7)])
    groups = (spans > 0.30).sum(0)
    return dict(
        strength=strength,
        quality=quality,
        before=whole,
        after=outer,
        cliff=cliff,
        occluder=occluder.max(0),
        far=far_out.min(0),
        groups=groups,
        late=persistence.max(0),
    )


def turn(e):
    return profile(*(e[k] for k in ("x", "gradient", "polarity", "near", "far", "front", "credit")))


def peak(x, energy, j, radius=1.25):
    """Local centre of mass, supported by both eyes."""
    take = abs(x - x[j]) <= radius
    weights = energy[take] ** 2
    need(weights.sum() > 0.0, "no_step")
    return float(weights @ x[take] / weights.sum())


def displaced(wall, obs):
    """A second physical edge separated by at least one blurred step width."""
    x = obs["x"]
    p = turn(obs)
    zero = np.where(x == 0.0)[0][0]
    need(
        p["after"][zero] > 0.75 and obs["near"][:, (x > 1.0) & (x < 4.0)].mean(1).min() > 0.70,
        "no_foreground_continuation",
    )
    # Q6 governs edge membership. It must not set a subpixel endpoint.
    # A repeated printed stripe can be stronger than the actual silhouette.
    j = np.argmax(np.where((x >= -1.0) & (x <= x.max() - 10.0), p["quality"], -1.0))
    need(x[j] >= 3.0 and p["strength"][j] > 0.30 and p["groups"][j] >= 5, "no_separate_contour")
    need(
        p["before"][j] > 0.70
        and p["late"][j] < 0.30
        and p["cliff"][j] > 0.40
        and p["occluder"][j] < 0.08
        and p["far"][j] > 0.25,
        "ambiguous_background",
    )
    # Refine *optically*. Positive and negative transitions can both be
    # present, but at a given height the two eyes must agree on the sign.
    alt = abs(x - x[j]) < 1.25
    j = int(np.argmax(p["strength"] * alt))
    dx = peak(x, p["strength"], j)
    need(3.0 <= dx <= x.max() - 10.0, "unresolved_step")
    shared = obs["credit"][:, abs(x - dx) <= 1.25].max(1)
    need(np.mean(shared > 0.25) > 0.5, "isolated_step")
    # Do not turn the grazing-side leverage into a large inferred length.
    need(dx / wall.length < 0.08, "unobservable_extension")
    return dx


def extend(v, wall, dx):
    axes, size = lines.basis(v)
    change = wall.shift(dx)
    need(0.0 < change < 0.08 * size[wall.index], "unobservable_extension")
    move = ((np.arange(8) & wall.bit) > 0) == (wall.sign > 0)
    proposal = np.asarray(v, float).copy()
    proposal[move] += change * wall.sign * axes[wall.index]
    return proposal


def switch(cam, ev, frames, model, trace):
    """Produce a new static proposal. No in-place edits to prior vertices."""
    from types import SimpleNamespace
    from ...joint import current
    from ...quality import visibility, solid_evidence
    from ...v19 import acquire
    from .. import airspace, hd_probe
    from udp_contest_v9 import reliable

    v = np.asarray(model["corners"], float)
    hd_probe.geometry(model, cam)
    hypotheses = []
    for index in (1, 2):
        try:
            wall = side(cam, v, index)
            data = evidence(cam, ev, wall)
            dx = displaced(wall, data)
            per = []
            for obs in ev.items[1:]:
                same = SimpleNamespace(eyes=(obs["left"], obs["right"]), med=ev.med, pairs=ev.pairs)
                per.append(displaced(wall, evidence(cam, same, wall)))
            need(np.max(abs(np.subtract(per, dx))) < 0.75, "unstable_edge")
            hypotheses.append((wall, dx, per))
        except measure.NUMERIC as exc:
            trace.setdefault("kept", []).append(str(exc)[:64])
    need(len(hypotheses) == 1, "no_unique_extension")
    wall, dx, dup = hypotheses[0]
    x = extend(v, wall, dx)
    need(np.array_equal(lines.facing(v, cam), lines.facing(x, cam)), "changed_visibility")
    trace.update(shift_px=dx, extension_mm=wall.shift(dx), axis=wall.index, half_px=dup)
    # Keep the upright and all already observed planes. The trace here
    # describes an independent replacement proposal before publication.
    candidate = dict(hd_probe.geometry(dict(corners=x), cam), method=model.get("method", "facets"))
    engine = current.Refit(SimpleNamespace(cam=cam), ev.eyes, *ev.observed, candidate)
    need((3 - wall.index) in engine.patch.supported, "unconfirmed_panel")
    acquire.half_check(trace, ev, engine)
    visibility.check(frames, cam, candidate)
    test = solid_evidence.check(candidate, cam, ev.eyes, ev.observed, refit=engine)
    need(not any(r["continues"] for r in test["bands"]), "other_wall_continues")
    airspace.verify(cam, candidate, ev)
    hit = hd_probe.prepare_q6(cam, candidate)
    for sample in ev.items[1:]:
        q, conf = sample["disp_q"], sample["conf"]
        confirm = hit(q, reliable(q, conf))
        need(confirm["ok"], confirm["reason"])
    return candidate
