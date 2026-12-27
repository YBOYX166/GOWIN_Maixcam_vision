"""Find a *missing* third pose of a confirmed fixed-pivot carton.

The two earlier fits supply a search volume only. The third shape is
estimated anew from its own lines and Q6 samples, without shape penalties.
Never publishes an estimate, opens a device, or assumes a rotation angle.
"""

from __future__ import annotations

import cv2
import numpy as np

from udp_contest_v9 import reliable
from ... import measure, panels
from ...joint import lines, current
from ...panels import need
from ...quality import replicate, repeat_projection, solid_evidence, visibility
from ...v19 import acquire
from .. import airspace, association, hd_evidence, hd_probe, multiview, roof


def reference(past, cam):
    need(len(past) == 2, "need_two_independent_fits")
    observations = []
    vertical = []
    for model in past:
        hd_probe.geometry(model, cam)
        item = replicate.Measurement.read(model, cam)
        multiview.novelty(observations, item)
        observations.append(item)
        vertical.append(lines.basis(np.asarray(model["corners"]))[0][0])
    points = np.array([r["xyz"] for r in past])
    u = lines.projection(points, cam)
    change = np.linalg.norm(u[:, 0] - u[:, 1], axis=-1).max()
    disp = cam["fx"] * cam["baseline_mm"] / points[:, 2]
    need(np.linalg.norm(np.subtract(*vertical)) <= np.sin(np.deg2rad(2.0)), "different_vertical")
    need(change <= repeat_projection.MAX_MOVE_PX and np.ptp(disp) <= 0.5, "different_pivot")
    return points.mean(0), np.mean([item.spans for item in observations], axis=0)


def initial(chart, center, dims):
    # Sample a half-turn, including both possible rotation directions.
    # No operator-supplied angles, yaw ordering or nearest-file convention.
    local = np.array([chart.u, chart.t]) @ center
    bins = np.deg2rad(np.arange(-90.0, 90.0, 0.5))
    pos = np.stack([roof.axes(a) @ local for a in bins])
    return np.column_stack(
        (pos - dims[:2] / 2.0, pos + dims[:2] / 2.0, bins, np.full(len(bins), dims[2]))
    )


def rank(chart, eyes, trials):
    """Long, paired polarity transitions along true *visible* edges.

    Use only the median stereo greys to initialize. No raw depth lookup
    or interpolated Q6 in the angular search.
    """
    vertices = []
    owners = []
    for i, p in enumerate(trials):
        verts = roof.vertices(chart, p)
        edges = np.array([t[:2] for t in lines.visible(verts, chart.cam)])
        vertices.append(verts[edges])
        owners.extend([i] * len(edges))
    segments = np.concatenate(vertices)
    # Sample in 3D. The viewing angles need not yield the same fractions in each eye.
    cloud = segments[:, 0, None] + np.linspace(0.08, 0.92, 23)[None, :, None] * (
        segments[:, 1, None] - segments[:, 0, None]
    )
    uv = lines.projection(cloud.reshape(-1, 3), chart.cam).reshape(2, len(segments), -1, 2)
    tangent = uv[:, :, -1] - uv[:, :, 0]
    length = np.linalg.norm(tangent, axis=-1)
    normals = tangent[:, :, [1, 0]] * [-1.0, 1.0] / np.maximum(length[:, :, None], 0.1)
    total = np.zeros(len(segments))
    for radius in [3.0, 1.25]:
        grad = np.stack(
            [
                lines.sample(image, pts + radius * norm[:, None])
                - lines.sample(image, pts - radius * norm[:, None])
                for image, pts, norm in zip(eyes, uv, normals, strict=True)
            ]
        )
        # Both eyes agree in sign over the segment. A clipped mean
        # limits the influence of text at a small number of positions.
        strength = np.minimum(abs(grad[0]), abs(grad[1]))
        paired = np.where(grad[0] * grad[1] > 0, np.sign(grad[0]) * np.minimum(strength, 22.0), 0.0)
        total += abs(np.mean(paired, axis=1))
    weight = np.minimum(1.0, length.min(axis=0) / 32.0)
    return np.bincount(owners, total * weight) / np.maximum(1.0, np.bincount(owners, weight))


def hypotheses(chart, eyes, center, dims):
    proposals = initial(chart, center, dims)
    score = rank(chart, eyes, proposals)
    sent = []
    for idx in np.argsort(-score, kind="stable"):
        if score[idx] <= 0.0 or score[idx] < 0.7 * score.max() or len(sent) >= 3:
            return
        if any(min(abs(idx - v), len(proposals) - abs(idx - v)) < 6 for v in sent):
            continue
        sent.append(idx)
        yield proposals[idx], float(score[idx])


def unrestricted(c, e, p, family):
    """Six-variable final step with all priors removed. Reject loss of rank."""
    v = roof.vertices(c, p)
    linked = lines.extract(e.eyes, v, c.cam, radius=2.5)
    skin = current.Patches(c, v, *e.observed, family)
    seg = linked.edges
    need(len(np.unique(seg, axis=0)) >= 5, "missing_edges")
    scale = np.zeros(len(skin.ids))
    for k, ids in zip(skin.supported, skin.by_face, strict=True):
        if k == 0 and family == "facets":
            continue
        scale[ids] = min(0.2, 16.0 / len(ids))

    def resid(q):
        vertices = roof.vertices(c, q)
        line = linked.distance(lines.projection(vertices, c.cam))
        return np.r_[line.ravel(), skin.predict(vertices) - skin.reference]

    dx = np.diag([0.02, 0.02, 0.02, 0.02, 0.00001, 0.02])
    weights = np.r_[np.tile(1.0 / linked.spread**2, 2), scale / 0.1**2]
    huber = np.r_[np.full(2 * len(seg), 0.75), np.full(len(scale), 0.20)]
    x = p.copy()
    for _ in range(4):
        error = resid(x)
        root = np.sqrt(weights / np.hypot(1.0, error / huber))
        jac = np.stack([(resid(x + d) - resid(x - d)) / (2 * d[i]) for i, d in enumerate(dx)], axis=1)
        matrix = jac * root[:, None]
        norms = np.linalg.norm(matrix, axis=0)
        need(np.all(norms > 1.0e-8), "missing_parameter")
        step, _, dim, s = np.linalg.lstsq(matrix / norms, -root * error, rcond=None)
        need(dim == 6 and s[-1] / s[0] > 1.0e-5, "weak_jacobian")
        x += step / norms
    return x


def certify(c, e, frames, p, method):
    cam = c.cam
    v = roof.vertices(c, p)
    b = dict(hd_probe.geometry(dict(corners=v), cam), method=method)
    engine = current.Refit(c, e.eyes, *e.observed, b)
    logging = {}
    acquire.half_check(logging, e, engine)
    visibility.check(frames, cam, b)
    bands = solid_evidence.check(b, cam, e.eyes, e.observed, refit=engine)
    need(not any(q["continues"] for q in bands["bands"]), "lateral_continuation")
    airspace.verify(cam, b, e)
    probe = hd_probe.prepare_q6(cam, b)
    # The raw endpoints, no spatial median or fill, must both agree.
    for i in (0, -1):
        q = frames[i]["disp_q"]
        hit = probe(q, reliable(q, frames[i]["conf"]))
        need(hit["ok"], hit["reason"])
    return b


def refit(c, e, frames, p, method):
    # Let the current exposure move all four walls, yaw and height,
    # irrespective of the two supporting models.
    for radius in (6.0, 3.0):
        p = roof.solve_plane(c, e, p, radius, method)
    p = unrestricted(c, e, p, method)
    return certify(c, e, frames, p, method)


def recover(frames, cam, previous, *, confirmed, fixed, trace=None):
    """Return a diagnostic pose only after checking both witnesses again.

    Physical identity, unchanged station and independent exposure ranges
    must be bound by the calling session. A missing pose cannot substitute
    for a new frame or certify any measurement.
    """
    need(confirmed is True and fixed is True, "confirm_one_fixed_pivot")
    cam = hd_probe.camera(cam, require_hd=True)
    center, dims = reference(previous, cam)
    hd_evidence.validate(frames)
    e = hd_evidence.evidence(frames, {})
    c, _ = hd_evidence.floor(e, cam)
    views = []
    diagnostics = {} if trace is None else trace
    for p, energy in hypotheses(c, e.eyes, center, dims):
        values = {"strength": energy, "yaw_deg": float(np.rad2deg(p[4]))}
        diagnostics.setdefault("search", []).append(values)
        for family in ("top", "facets"):
            try:
                test = refit(c, e, frames, p.copy(), family)
                result = association.association([*previous, test], cam, fixed=True)
                views.append((test, result["loss"]))
                values[family] = "ok"
            except measure.NUMERIC as ex:
                values[family] = str(ex)[:92]
    need(views, "no_supported_turn")
    box = min(views, key=lambda item: item[1])[0]
    for other, _ in views:
        for eye in ("left", "right"):
            delta = np.asarray(box[eye]) - np.asarray(other[eye])
            need(
                np.linalg.norm(delta, axis=1).max() <= repeat_projection.MAX_MOVE_PX,
                "ambiguous_recovery",
            )
    return box
