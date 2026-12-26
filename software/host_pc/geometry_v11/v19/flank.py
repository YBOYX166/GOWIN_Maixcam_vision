"""Independent, near-horizontal two-wall candidate. No dimensions or floor preset.

This solver models the physical occluding contour of the short face. Two eyes
can see different backgrounds beyond that contour, so the sign of the vertical
contrast can change. In that case a range jump and independent termination of
the matching foreground are mandatory. This module can only nominate two open, measured faces for a preview.
A nearly end-on second plane is never accepted as certified box depth.
"""

from dataclasses import dataclass

import cv2
import numpy as np
from udp_contest_v9 import DTYPE

from .. import field_solve, measure, panels
from ..field_lab import panel
from ..joint import bundle, current, facets, lines
from ..optics import native
from ..panels import need
from . import acquire, discover_planes as walls
from .work_cut import uninterrupted
from .tracked_motion import Guard
from .lock import Lock
from ..quality import solid_evidence, visibility

# Neither raw data, confidence, Q6 nor the motion veto goes through this curve.
_DARK = np.rint(np.sqrt(np.arange(256, dtype=float) * 255.0)).astype("uint8")
_DARK.flags.writeable = False


def lightcurve(eyes):
    return tuple(cv2.LUT(im, _DARK) for im in eyes)


@dataclass(frozen=True)
class Front:
    normal: np.ndarray
    distance: float
    tangent: np.ndarray
    up: np.ndarray
    foot: float
    cap: float
    width_end: float
    fold: float
    support: np.ndarray
    scale: float

    def vertices(self, end, length):
        first = self.distance * self.normal + self.fold * self.tangent + self.foot * self.up
        wide = (end - self.fold) * self.tangent
        short = length * self.normal
        if self.tangent[0] > 0.0:
            wide, short = short, wide
        return first + lines.COEFFICIENTS @ np.stack([(self.cap - self.foot) * self.up, wide, short])


def dominant(ev, cam, checkpoint=uninterrupted, wall_cache=None):
    """Require one dominant connected face, and veto a competing near object."""
    if wall_cache is None:
        uv, r, d = walls.tiles(ev, cam)
        total = len(uv)
        accepted = []
        for idx in walls.candidates(uv, r, d):
            checkpoint("front_plane")
            try:
                a = walls.confirm(idx, uv, r, d, ev, cam)
            except measure.NUMERIC:
                continue
            accepted.append(a)
    else:
        total, accepted = wall_cache
    need(len(accepted) <= 12, "competing_foreground")
    need(accepted, "missing_main_plane")
    tallest = max(accepted, key=lambda a: len(a.xyz))
    need(len(tallest.xyz) >= max(70, 0.12 * total), "no_dominant_face")
    near = np.median(tallest.xyz[:, 2])
    for other in accepted:
        if other is tallest:
            continue
        # The adjacent plane may also be independently recovered. Two
        # comparable near fronts are ambiguous, even if one has stronger ink.
        if (
            len(other.xyz) > 0.48 * len(tallest.xyz)
            and np.median(other.xyz[:, 2]) < 1.25 * near
            and abs(tallest.normal @ other.normal) > 0.14
        ):
            raise ValueError("competing_foreground")
    return tallest


def contacts(ev, cam, wall, *, trace=None):
    """Fit physical axes in the main plane from paired image segments."""
    a = wall.normal
    tx = panels.unit(np.cross([0.0, -1.0, 0.0], a))
    tx *= np.sign(tx[2])
    normal = panels.unit(np.cross(a, tx))
    normal *= -np.sign(normal[1])
    t = np.stack([tx, normal], axis=1)
    center = wall.distance * a + t @ np.median(wall.xyz @ t, axis=0)
    scale = center[2] / cam["fx"]
    need(scale > 0.0 and abs(a[1]) < 0.30 and tx[2] > 0.14, "no_oblique_front")
    xy = (wall.xyz - center) @ t / scale
    patch = panel.Surface(a, wall.distance, wall.sigma, center, t, scale, xy, None)
    rotation = panel.orient(ev.eyes, cam, patch)
    b, up = (t @ rotation).T
    need(-up[1] > 0.91 and -0.24 < up[2] < 0.08 and b[2] > 0.12, "unresolved_vertical")
    extent = wall.xyz @ np.stack([b, up]).T
    lo, hi = np.percentile(extent, [0.5, 99.5], axis=0)
    need(min(hi - lo) > 48.0 * scale, "small_dominant_plane")
    mid = center @ t @ rotation
    lower, upper = (lo - mid) / scale, (hi - mid) / scale
    ends = [panel.scan(ev.eyes, cam, patch, rotation, lower, upper, 1, s, 12.0) for s in (-1, 1)]
    need(
        max(abs(row[1]) for row in ends) < 0.065 and abs(ends[0][1] - ends[1][1]) < 0.05,
        "inconsistent_upright",
    )
    foot, cap = [row[0] * scale + mid[1] for row in ends]
    need(foot < -4 * scale and cap > 3 * scale and cap - foot > 45 * scale, "outside_near_level_view")
    need(
        ((extent[:, 1] >= foot - 2 * scale) & (extent[:, 1] <= cap + 2 * scale)).mean() > 0.985,
        "inscribed_height",
    )
    # The crossing of the two surfaces must occur inside the short end
    # sampled by the first plane. Only independent native pixels *behind*
    # this first plane can vote for the second plane.
    q, valid = ev.observed
    y, x = np.nonzero(valid)
    d = q[y, x] / 64.0 - cam["d_cx"]
    ok = (d > 3.0) & (d < 96.0) & (x > d + 3.0)
    d, x, y = d[ok], x[ok], y[ok]
    rays = panels.rays(np.column_stack([x, y]), cam)
    xyz = rays * (cam["fx"] * cam["baseline_mm"] / d[:, None])
    level = xyz @ up
    along = xyz @ b
    recess = xyz @ a - wall.distance
    inside = (
        (level > foot + 0.10 * (cap - foot))
        & (level < cap - 0.10 * (cap - foot))
        & (recess > 8.0 * scale)
        & (recess < 0.65 * (hi[0] - lo[0]))
        & (abs(along - lo[0]) < 10 * scale)
    )
    need(inside.sum() >= 80, "no_independent_side")
    fold = float(np.median(along[inside]))
    need(fold > 0 and fold - cam["baseline_mm"] * b[0] > 0 and hi[0] > fold + 48 * scale, "invisible_fold")
    predicted = cam["fx"] * cam["baseline_mm"] * (rays @ b) / fold
    near = inside & (abs(d - predicted) < 0.75)
    mask = np.unique((y[near] // 8) * 80 + x[near] // 8)
    need(
        near.sum() >= 60
        and len(mask) >= 10
        and np.ptp(y[near]) >= 45
        and np.ptp(x[near]) >= 6
        and np.ptp(level[near]) > 0.50 * (cap - foot),
        "no_side_span",
    )
    split = []
    for slot in (1, 2):
        valid = ev.pairs[slot, y[near], x[near]]
        diff = ev.med[slot, y[near], x[near]] / 64.0 - cam["d_cx"] - predicted[near]
        need(
            valid.sum() >= max(48, 0.60 * near.sum()) and np.median(abs(diff[valid])) < 0.50,
            "side_disagreement",
        )
        split.append(float(np.median(diff[valid])))
    need(abs(split[0] - split[1]) < 0.14, "side_moved")
    if trace is not None:
        trace.update(
            front_cells=int(len(wall.xyz)),
            side_cells=int(len(mask)),
            side_votes=int(near.sum()),
            half_offsets=split,
        )
    return Front(a, wall.distance, b, up, foot, cap, hi[0], fold, wall.xyz, scale)


def profile(ev, cam, face, *, side):
    """Probe a calibrated vertical strip on either visible plane, in pixel units."""
    a, b = face.normal, face.tangent
    start = face.distance * a + face.fold * b
    axis = a if side else b
    width = face.width_end - face.fold
    ref = start if side else start + axis * width
    mid = 0.5 * (face.foot + face.cap)
    # Parameterise the sweep in projected pixels of the left camera.
    # Projecting a constant offset in millimetres would undersample near
    # corners and give multiple nearly identical votes at grazing angles.
    p = ref + face.up * mid
    jac = np.linalg.norm((axis[:2] - p[:2] * (axis[2] / p[2])) * [cam["fx"], cam["fy"]]) / p[2]
    need(jac > 0.0 and np.isfinite(jac), "edge_on_side")
    max_span = width * jac / (1.0 + width * axis[2] / p[2])
    domain = np.arange(0.0, min(max_span, 192.0), 0.25) if side else np.arange(-16.0, 16.1, 0.25)
    need(len(domain) >= 48 and np.all(jac - domain * axis[2] / p[2] > 0.0), "short_search")
    delta = domain / (jac - domain * axis[2] / p[2])
    offsets = delta + (0.0 if side else width)
    levels = np.linspace(face.foot, face.cap, 66)[5:-5]
    stripe = start + offsets[:, None, None] * axis + levels[:, None] * face.up
    grid = lines.projection(stripe, cam)
    outer = start + offsets[:, None, None] * axis + np.array([face.foot, face.cap])[:, None] * face.up
    ends = lines.projection(outer, cam)
    inside = ((ends > 3.0) & (ends < np.array([636.0, 476.0]))).all((0, 2, 3))
    span = np.flatnonzero(inside)
    need(len(span) >= 44 and np.all(np.diff(span) == 1), "clipped_sweep")
    domain, offsets, grid, ends = domain[span], offsets[span], grid[:, span], ends[:, span]
    z = stripe[span, :, 2]
    x, y = np.rint(grid[0]).astype("i").transpose(2, 0, 1)
    q, use = ev.observed
    native_ok = use[y, x]
    residual = q[y, x] / 64.0 - cam["d_cx"] - cam["fx"] * cam["baseline_mm"] / z
    agree = native_ok & (abs(residual) < 0.8)
    behind = native_ok & (residual < -2.0)
    on, far = agree.mean(1), behind.mean(1)
    score = np.cumsum(on - far)
    cut = int(np.argmax(score))
    need(cut >= 16 and cut + 16 < len(score), "open_boundary")
    ii = np.arange(len(score))

    def pick(amount):
        return np.clip(ii + int(round(4 * amount)), 0, len(score) - 1)

    # Q6 transition gives a neighbourhood, not a silhouette. In particular
    # an untextured border can end several pixels after the last good code.
    pts = np.minimum(1.0, np.cumsum(on[::-1])[::-1] / 6.0)
    filled = on[pick(-3.0)] + on[pick(-5.0)]
    outside = (on[pick(3.0)] + on[pick(5.0)]) * 0.5
    background = (far[pick(3.0)] + far[pick(5.0)]) * 0.5
    step = np.gradient(grid, axis=1)
    unit = step / np.maximum(1.0e-6, np.linalg.norm(step, axis=-1))[..., None]
    grad = np.array(
        [
            lines.sample(i, p + 1.4 * t) - lines.sample(i, p - 1.4 * t)
            for i, p, t in zip(ev.eyes, grid, unit, strict=True)
        ]
    )
    paired = np.minimum(abs(grad[0]), abs(grad[1])) * (grad[0] * grad[1] > 0.0)
    signed = np.sign(grad[0]) * np.clip(paired / 18.0, 0.0, 1.0)
    shared = abs(signed.mean(1))
    images = np.array([lines.sample(i, p) for i, p in zip(ev.eyes, grid, strict=True)])
    loss = np.minimum(1.0, abs(images[0] - images[1]) / 48.0)
    delta = loss[pick(2.0)] - loss[pick(-2.0)]
    gap = delta.mean(1)
    # Separate silhouette from ink by the termination of perpendicular
    # boundaries. An occluder must also terminate the original depth plane.
    dirs = np.gradient(ends, axis=1)
    dirs /= np.maximum(1.0e-8, np.linalg.norm(dirs, axis=-1))[..., None]
    across = dirs[..., [1, 0]] * [-1.0, 1.0]
    transverse = np.array(
        [
            lines.sample(i, p + 1.7 * t) - lines.sample(i, p - 1.7 * t)
            for i, p, t in zip(ev.eyes, ends, across, strict=True)
        ]
    )
    fall = np.maximum(0.0, abs(transverse[:, pick(-2.0)]) - abs(transverse[:, pick(2.0)]))
    rim = np.minimum(1.0, fall.min(0).max(1) / 90.0)
    local = (
        (abs(domain - domain[cut]) < 5.0)
        & (ii >= 16)
        & (ii + 16 < len(score))
        & (outside < 0.16)
        & (filled > 0.18)
        & (pts < 0.64)
    )
    # A rim alone can sit inside a bevel or an internal stripe. A shared
    # gradient can instead become invisible when each eye sees different
    # backgrounds. Allow all three hypotheses to compete at each location.
    # A binocular loss step needs both a change of range and termination
    # of the perpendicular edge. Never erase a competing explanation.
    paired_score = shared * (1.0 + 0.3 * rim)
    occluded = (gap > 0.18) & (background > 0.22) & ((delta > 0.10).mean(1) > 0.35) & (rim > 0.24)
    disocclusion = np.where(occluded, gap * (1.0 + rim), 0.0)
    contact = np.where(
        (rim > 0.24) & (outside < 0.10) & (filled > 0.6), rim / (1.0 + 2.0 * background), 0.0
    )
    options = np.stack([paired_score, disocclusion, contact])
    options[:, ~local] = 0.0
    kind, at = np.unravel_index(options.argmax(), options.shape)
    strength = float(options[kind, at])
    need(strength > 0.20, "no_exterior_step")
    need(not (kind == 2 and side and background[at] < 0.24), "printed_rim")
    region = np.flatnonzero((abs(domain - domain[at]) <= 1.75) & (options[kind] > 0.35 * strength))
    position = np.average(offsets[region], weights=options[kind, region] ** 2)
    # Equal evidence at a different contour is not a confident decision.
    other = options[:, abs(domain - domain[at]) > 2.75]
    need(not other.size or other.max() < 0.86 * strength, "ambiguous_silhouette")
    witness = agree[(domain < domain[at] - 1.0) & (domain > domain[at] - 9.0)]
    need(len(witness) > 0 and witness.any(0).mean() > 0.24, "unsupported_silhouette")
    return float(position), dict(
        kind=("paired", "disocclusion", "rim")[kind],
        strength=strength,
        transition_px=float(domain[at] - domain[cut]),
        pixels=float(domain[at]),
        near=float(outside[at]),
        far=float(background[at]),
        continued=float(pts[at]),
    )


def solve(ev, cam, frames, *, checkpoint=uninterrupted, trace=None, wall_cache=None,
          zones=None, timing=None):
    """Calculate a hypothesis and require spatial, temporal and optical agreement."""
    trace = {} if trace is None else trace
    wall = dominant(ev, cam, checkpoint, wall_cache)
    face = contacts(ev, cam, wall, trace=trace)
    checkpoint("front_contacts")
    width, trace["front"] = profile(ev, cam, face, side=False)
    depth, trace["side"] = profile(ev, cam, face, side=True)
    checkpoint("side_contacts")
    need(width > depth > 0.0, "unresolved_order")
    corners = face.vertices(width + face.fold, depth)
    uv = lines.projection(corners, cam)
    need((uv > 5.0).all() and (uv < [635.0, 475.0]).all(), "truncated_box")
    need((np.linalg.norm(uv[:, [2, 4]] - uv[:, 0, None], axis=-1) > 12.0).all(), "narrow_side")
    along = face.support @ face.tangent - face.fold
    active = (along > -3.0 * face.scale) & (along < width + 3.0 * face.scale)
    need(active.mean() > 0.98 and np.ptp(along[active]) > 0.85 * width, "incomplete_plane")
    chart = native.Chart((face.up, -face.foot), cam)
    box = dict(measure.geometry(lines.basis(corners)[1][[1, 2, 0]], corners, cam), method="facets")
    raw = bundle.quantized_observations(cam, corners, *ev.observed)
    need(min(raw.counts[1:]) >= 6, "sparse_side")
    flat = facets.flat_challenge(cam, corners, *ev.observed)
    need(flat["gain_px"] > 2.0 / 64.0, "printed_panel")
    checks = facets.outlines(chart, ev.eyes, box)
    need(
        checks["fold"] > 0.12 and checks["corner"] > 0.25 and checks["short_arc"] > 0.15, "unconfirmed_end"
    )
    trace.update(tiles=list(map(int, raw.counts)), flat_gain_px=flat["gain_px"], outline=checks)
    checkpoint("fold_witness")
    if zones is not None:
        zones.disjoint(box)
    if timing is None:
        field_solve.witness(corners, frames, cam)
    else:
        from . import burst_fast
        burst_fast.witness(corners, frames, cam, trace=timing)
    visibility.check(frames, cam, box)
    solid_evidence.outside(box, cam, ev.observed)
    checkpoint("fold_refit")
    eyes = lightcurve(ev.eyes)
    engine = current.Refit(chart, eyes, *ev.observed, box)
    acquire.half_check(trace, ev, engine)
    solid_evidence.check(box, cam, eyes, ev.observed, refit=engine)
    trace.update(
        source="optical_fold", floor_observed=False, normal=chart.n.tolist(), height_mm=float(chart.h)
    )
    return chart, box, engine


def sensitivity(corners, cam):
    """Worst local change in mm for a 1 px shift of each endpoint.

    Both cameras and both ends of a vertical edge must resolve its horizontal
    extent. This is a conditioning diagnostic, not a confidence interval.
    """
    points = np.asarray(corners, float)
    dirs = points[[2, 4]] - points[0]
    lengths = np.linalg.norm(dirs, axis=1)
    need(min(lengths) > 0.0, "zero_facet")
    axes = dirs / lengths[:, None]
    p = points[[[2, 3], [4, 5]]]
    q = p[..., None, :] - np.array([[0.0, 0.0, 0.0], [cam["baseline_mm"], 0.0, 0.0]])
    z = q[..., 2:]
    need((z > 0.0).all(), "negative_projection")
    direction = axes[:, None, None, :]
    jac = (direction[..., :2] - q[..., :2] * direction[..., 2:] / z) * [cam["fx"], cam["fy"]] / z
    scale = np.linalg.norm(jac, axis=-1).min(axis=(1, 2))
    need(np.isfinite(scale).all() and (scale > 0.0).all(), "singular_facet")
    return (1.0 / scale).tolist()


def visible(model, cam, supported, frame):
    """Export only six measured vertices. Do not forward any volume fields."""
    need(model.get("fresh") and model.get("method") == "facets", "no_current_facets")
    evidence = model["evidence"]
    surface = dict(zip(supported, evidence["measured"], strict=True))
    # Edge 0->2 is contained in plane normal 2, 0->4 in plane normal 1.
    counts = [int(surface.get(i, 0)) for i in (2, 1)]
    number = int(evidence["lines"])
    need(min(counts) >= 8 and number >= 4, "missing_facet_witness")
    corners = np.asarray(model["corners"][:6], float)
    need(corners.shape == (6, 3) and np.isfinite(corners).all(), "invalid_facet")
    projections = lines.projection(corners, cam)
    need((projections > 4.0).all() and (projections < [636.0, 476.0]).all(), "clipped_facet")
    ray = projections[:, 1] - projections[:, 0]
    delta = projections[:, [2, 4]] - projections[:, 0, None]
    # A visible fold separates the two plane projections in both eyes.
    span = ray[:, None, 0] * delta[:, :, 1] - ray[:, None, 1] * delta[:, :, 0]
    need(
        (np.prod(span, axis=1) < 0.0).all()
        and (ray[:, 1] < 0.0).all()
        and (abs(span) > 12.0 * np.linalg.norm(ray, axis=1)[:, None]).all(),
        "edge_on_facet",
    )
    return dict(
        frame=measure.identity(frame),
        method="observed_facets",
        corners=corners.tolist(),
        left=projections[0].tolist(),
        right=projections[1].tolist(),
        measured=counts,
        lines=number,
        uncertainty_mm=sensitivity(corners, cam),
        accuracy_verified=False,
    )


class TapCoverage:
    """Inverse proof of isolation from the 640 x 480 rectification domain.

    The legacy motion policy intentionally refuses any unaccounted movement,
    including hot samples that have no rectified address. For the open preview
    only, a separate proof can certify that a very small change in a discarded
    border does not address *any* output pixel. The mask covers the halo, both
    eyes and all four bilinear taps, even zero-weight or row-wrapping taps.
    """

    def __init__(self, rays):
        from .tracked_motion import SHAPE, HALO

        self.mask = []
        for eye in range(2):
            direct = np.zeros(SHAPE, "u1")
            src = rays.index[..., eye][rays.usable[..., eye]]
            need(len(src) >= direct.size // 2, "incomplete_aperture")
            raw = direct.ravel()
            # Flattened addressing matches the hardware and reference plan.
            for shift in (0, 1, SHAPE[1], SHAPE[1] + 1):
                raw[src + shift] = 1
            self.mask.append(cv2.dilate(direct, HALO))
        self.max_samples = 0.08 * direct.size / HALO.size

    def isolated(self, masks):
        # Bound the pre-map extent even in the worst case of disjoint halos.
        hits = sum(cv2.countNonZero(mask) for mask in masks)
        return 0 < hits < self.max_samples and all(
            not cv2.countNonZero(cv2.bitwise_and(a, b)) for a, b in zip(self.mask, masks, strict=True)
        )


class PreviewGuard(Guard):
    def __init__(self, anchor, rays, proposal, zones):
        super().__init__(anchor, rays, proposal, zones)
        self.coverage = TapCoverage(rays) if self.packed is not None else None
        self.outside_changes = 0

    def changes(self, raw):
        try:
            return super().changes(raw)
        except ValueError as exc:
            # The packed kernel clears *both* masks on every call. A global
            # lighting fault, an interior change, or an unproven portable
            # input can never enter this exception.
            if (
                str(exc) != "broad_motion"
                or self.coverage is None
                or not self.coverage.isolated(self.packed.masks)
            ):
                raise
            self.outside_changes += 1
            return None


class Probe:
    """One immutable, non-metric preview proposal. Never a Confirm or a Follow."""

    def __init__(self, engine, eyes, stable, guard, cam):
        self.lock = Lock(engine, eyes, differential=True, stable=stable)
        self.guard = guard
        self.cam = cam
        self.eye_keys = ()

    def challenge(self, data, frame):
        if self.guard is not None:
            latest = self.guard.before(np.frombuffer(frame["raw"], DTYPE).reshape(480, 640))
        model = self.lock.update(lightcurve(data[:2]), *data[2:])
        if self.guard is not None:
            self.guard.after(model, latest)
        return visible(model, self.cam, self.lock.engine.patch.supported, frame)


def seed(ev, cam, frames, zones, rays, wall_cache, checkpoint, *, timing=None):
    """Uses evidence from the same immutable eight-frame burst. No extra captures."""
    checkpoint("facets")
    _, box, engine = solve(ev, cam, frames, checkpoint=checkpoint, wall_cache=wall_cache,
                           zones=zones, timing=timing)
    checkpoint("facets_observed")
    guard = PreviewGuard(frames[-1], rays, box, zones) if zones is not None else None
    return Probe(engine, lightcurve(ev.eyes), ev.observed[1], guard, cam)
