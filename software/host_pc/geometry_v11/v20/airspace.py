"""Negative evidence for static cuboids, using rays not selected by the fit."""

import numpy as np

from .. import panels
from ..joint import lines
from ..panels import need


def obstruction(cam, corners, code, valid):
    """Find native returns which occupy the free space above a claimed lid.

    The fitted planes cannot vote here. An observation must stay above the
    roof for its entire half-pixel disparity error interval and intersect an
    upright extrusion of the footprint. Edge proximity alone is insufficient.
    Report spatial support in 8x8 pixel tiles so adjacent samples of the same
    matching window cannot masquerade as independent evidence.
    """
    v = np.asarray(corners, float)
    n, sizes = lines.basis(v)
    q = code[::2, ::2]
    d = q.astype(float) / 64.0 - cam["d_cx"]
    fb = cam["fx"] * cam["baseline_mm"]
    mask = valid[::2, ::2] & (d > 0.5) & (q > 0) & (q < 6144)
    # The top projects within the horizontal span of a fixed vertical
    # extrusion only approximately, so restrict by depth, never a guessed ROI.
    y, x = np.nonzero(mask)
    d = d[y, x]
    z_lo, z_hi = fb / (d + 0.5), fb / (d - 0.5)
    ray = panels.rays(np.column_stack((x * 2, y * 2)), cam)
    projection = ray @ n.T
    origin = v[0] @ n.T
    v0 = projection * z_lo[:, None] - origin
    v1 = projection * z_hi[:, None] - origin
    low = np.minimum(v0, v1)
    high = np.maximum(v0, v1)
    # The projected guard and tile are fixed in sensor units. No size
    # table, range tier or instance identifier is passed to this function.
    eps = z_hi * 3.0 / min(cam["fx"], cam["fy"])
    overhead = low[:, 0] > sizes[0] + eps
    near = ((high[:, 1:] >= -eps[:, None]) & (low[:, 1:] <= sizes[1:] + eps[:, None])).all(1)
    take = overhead & near
    cols = (q.shape[1] + 3) // 4
    cells = (y[take] // 4) * cols + x[take] // 4
    hist = np.bincount(cells, minlength=((q.shape[0] + 3) // 4) * cols).reshape(-1, cols)
    return hist >= 4


def verify(cam, box, ev):
    maps = [
        obstruction(cam, box["corners"], q, mask)
        for q, mask in zip(ev.med[1:], ev.pairs[1:], strict=True)
    ]
    common = maps[0] & maps[1]
    rows, cols = np.nonzero(common)
    # Repeated and spatially distributed in both temporal halves. Four
    # tiles in one row may be a single depth discontinuity.
    blocked = len(rows) >= 4 and np.ptp(rows) >= 2 and np.ptp(cols) >= 2
    need(not blocked, "occupied_above_lid")
    return dict(blocked_tiles=len(rows), half_tiles=[int(a.sum()) for a in maps])


def credible(box, trace, ref):
    """An earlier solved shape is a consistency test, never an input size."""
    need(
        trace.get("visibility") == "checked"
        and trace.get("reason") == "ok"
        and trace.get("accuracy_verified") is False
        and not trace["used_reference"],
        "unchecked_surface",
    )
    if ref is not None:
        a = np.asarray(ref["dims"], float)
        b = np.asarray(box["dims"], float)
        need(a.shape == b.shape == (3,) and min(a) > 0.0 and min(b) > 0.0, "missing_size")
        need(max(abs(np.log(a / b))) <= np.log(1.08), "unresolved_shape_change")
    return True


def inspect(frames, cam, box, proof, ref):
    from . import hd_evidence

    credible(box, proof, ref)
    # Only after the complete 8-exposure fit. Reuse the exact observed
    # medians of addresses from each disjoint half; do not synthesize data.
    evidence = hd_evidence.evidence(frames, {})
    return verify(cam, box, evidence)
