"""Multi-view metric registration of printed cartons, experimental and offline.

The inputs are three *bursts*, never externally supplied extents or yaw.
A fixed station, common pivot and a single physical carton are required.
No live current pose or certified dimensions are published.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from ... import measure
from ...joint import lines
from ...quality import repeat_projection
from ...panels import need
from .. import hd_probe, multiview, rigid, turnset
from .. import perimeter
from . import ties

LIMIT = repeat_projection.MAX_MOVE_PX


def initial(boxes, cam):
    """Seed a *single* 3-visit model using the least foreshortened spans.

    Single-visit orientations and projections are starting observations,
    not three estimates to pool. Check projected movement after refitting.
    """
    need(len(boxes) == 3, "three_seeds_required")
    for b in boxes:
        hd_probe.geometry(b, cam)
    bases, lens = map(
        np.stack, zip(*(lines.basis(np.asarray(b["corners"])) for b in boxes), strict=True)
    )
    centroids = np.array([b["xyz"] for b in boxes])
    up = rigid.unit(bases[:, 0].mean(0))
    need(np.linalg.norm(np.ptp(bases[:, 0], axis=0)) <= np.sin(np.radians(2.0)), "different_vertical")
    proj = lines.projection(centroids, cam)
    need(np.max(np.linalg.norm(np.ptp(proj, axis=1), axis=-1)) <= LIMIT, "pivot_moved")
    disp = cam["fx"] * cam["baseline_mm"] / centroids[:, 2]
    need(np.ptp(disp) <= 0.5, "pivot_depth_changed")
    x = rigid.unit(bases[:, 1] - np.outer(bases[:, 1] @ up, up))
    y = np.cross(up, x)
    y *= np.sign(np.sum(y * bases[:, 2], axis=-1, keepdims=True))
    la = rigid.Layout(up, x, y, lens[:, 1] >= lens[:, 2])
    s = np.asarray([b["dims"] for b in boxes])
    c = np.mean(centroids, axis=0)
    ray = -c / np.linalg.norm(c)

    strength = abs(ties.axes(ties.normaliser(la), np.zeros(9)) @ ray)
    dims = np.r_[s[strength[1].argmax(), 0], s[strength[0].argmax(), 1], np.median(s[:, 2])]
    need(dims[0] > dims[1] * (1 + multiview.MAX_SPREAD), "ambiguous_axis")
    yaw = np.degrees(np.arctan2(*strength))
    need(min(np.diff(np.sort(yaw))) >= multiview.MIN_SEPARATION, "repeat_bearing")
    return la, np.r_[dims, c, np.zeros(3)]


def average(shots):
    # Avoid materialising a 3 x 8 x 720 x 1280 array.
    result = []
    for burst in shots:
        row = []
        for name in ("left", "right"):
            val = np.zeros_like(burst[0][name], dtype=np.uint16)
            for f in burst:
                val += f[name]
            row.append(np.rint(val.astype("f") / len(burst)).astype("u1"))
        result.append(row)
    return result


def informative(network):
    # Visibility differs between eyes. Require a spanning tree *in both*
    # and at least one wall in each of the two orthogonal directions.
    for e in (0, 1):
        edges = set()
        axes = set()
        for axis, eye, i, j, count in network.trace():
            if eye == e:
                edges.add((i, j))
                axes.add(axis)
        need(len(edges) >= 2 and len(axes) == 2, "unlinked_prints")


def fit(p, net, terms):
    """A specular or printed stripe can affect an entire fitted line.

    Correlated edge residuals share a weight across the 14 effective
    samples used in lines.extract. Range samples keep their original weights.
    """
    informative(net)
    residual, wt, soft, _ = terms
    wt = wt * np.where(soft > 0.4, 1 / 14.0, 1.0)

    def value(q):
        geo = residual(q)
        e = net.errors(q)
        return np.r_[
            geo * np.sqrt(wt * 2.0 / (np.hypot(1.0, geo / soft) + 1)),
            e * np.sqrt(2.0 / (np.hypot(1.0, e / 0.35) + 1)),
        ]

    result = least_squares(value, p, max_nfev=15, x_scale="jac", ftol=1.0e-7)
    need(result.success and np.isfinite(result.x).all(), "non_convergent")
    mag = np.linalg.norm(result.jac, axis=0)
    need(np.min(mag) > 1e-9 and np.linalg.cond(result.jac / mag) < 1.0e4, "degenerate_print")
    return result.x


def confirm(network, p):
    """Separate grayscale exposures for a check of all shared sides."""
    informative(network)
    err = network.errors(p).reshape(-1, 4)
    length = np.linalg.norm(err.reshape(-1, 2, 2), axis=-1).max(1)
    rows = []
    offset = 0
    for axis, eye, i, j, n in network.trace():
        portion = length[offset : offset + n]
        offset += n
        median = float(np.median(portion))
        good = float(np.mean(portion < 1.0))
        need(median < 0.75 and good >= 0.65, "print_disagreement")
        rows.append(dict(axis=axis, eye=eye, i=i, j=j, count=n, med_px=median, inlier=good))
    return rows


def certify(boxes, la, cam, p, shots):
    record = []
    drift = []
    for box, v, slot in zip(boxes, la.vertices(p), shots, strict=True):
        out = dict(hd_probe.geometry(dict(corners=v, dims=p[:3]), cam), method="faceprint")
        prev = np.asarray(box["corners"])
        need(np.array_equal(lines.facing(prev, cam), lines.facing(v, cam)), "changed_face")
        delta = lines.projection(v, cam) - lines.projection(prev, cam)
        shift = float(np.linalg.norm(delta, axis=-1).max())
        need(shift <= LIMIT, "projection_disagrees")
        turnset.check(slot, out, cam)
        record.append(out)
        drift.append(shift)
    return record, drift


def shared(shots, cam, boxes, trace):
    # Initial lines may be locally biased. Re-estimate all angles and
    # extents together, then independently check folds, depth and transfer.
    la, start = initial(boxes, cam)
    visits = [rigid.Feature.observe(b, cam, f[3]) for b, f in zip(boxes, shots, strict=True)]

    terms = rigid.system(la, visits, cam)
    eyes = average([s[:4] for s in shots])
    p = start
    for _ in range(2):
        m = ties.collect(la, p, cam, eyes)
        trace.setdefault("associations", []).append(m.trace())
        p = fit(p, m, terms)
    need(np.max(abs(p[6:])) < np.deg2rad(multiview.MIN_SEPARATION * 0.5), "turn_outside_basin")
    hold = average([s[4:8] for s in shots])
    check = ties.collect(la, p, cam, hold)
    trace["print_check"] = confirm(check, p)
    measured, trace["shift_px"] = certify(boxes, la, cam, p, shots)
    return measured


def estimate(shots, cam, *, confirmed, fixed):
    """Estimate solely from immutable 8+3 exposures at each stop.

    The caller authenticates the camera, object, order and independence.
    Seeds and Q6 use the full 8. The print term is fitted on 4 then
    checked on 4. The last 3 exposures of each stop only test Q6.
    """
    need(confirmed is True and fixed is True, "confirm_same_pivot")
    cam = hd_probe.camera(cam, require_hd=True)
    turnset.bind(shots, [{} for _ in shots], cam)
    trace = {}
    result = dict(
        accepted=False, diagnostic_only=True, accuracy_verified=False, repeat_only=True, detail=trace
    )
    try:
        seeds = [perimeter.propose(s, cam, None)["acquire"] for s in shots]
        result["seeds"] = seeds
        boxes = [s["model"] for s in seeds]
        need(all(boxes), "missing_view")
        for slot, b in zip(shots, boxes, strict=True):
            turnset.check(slot, b, cam)
        values = shared(shots, cam, boxes, trace)
        result.update(accepted=True, reason="ok", views=values)
    except measure.NUMERIC as ex:
        result["reason"] = str(ex)[:96] or "rejected"
    return result
