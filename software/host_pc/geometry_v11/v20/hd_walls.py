"""Support-independent 720p wall nomination without VGA cell aliasing."""
from itertools import combinations
import numpy as np

from .. import measure, panels
from ..joint import facets, uprights
from ..optics import bootstrap
from ..panels import need
from ..v19 import discover_planes as planes, discover_roof, track_seed


def tiles(ev, cam):
    """One original pixel per 16x16 tile; keep the native ray and Q6 code."""
    q, usable = ev.observed
    y, x = np.nonzero(usable & (q > 0) & (q < 6144))
    need(len(x) >= 256, "no_native_pair")
    code = q[y, x].astype("i4")
    key = y // 16 * ((q.shape[1] + 15) // 16) + x // 16
    order = np.argsort(key * 8192 + code)
    _, start, count = np.unique(key[order], return_index=True, return_counts=True)
    keep = count >= 4
    ids = order[start[keep] + count[keep] // 2]
    d = code[ids] / 64. - cam["d_cx"]
    valid = (d > 3.) & (x[ids] > d + 3.)
    need(valid.sum() >= 26, "too_few_planar_cells")
    uv = np.column_stack([x[ids], y[ids]])[valid]
    return uv, panels.rays(uv, cam), d[valid]


def find(ev, cam, frames):
    """Topology alone uses the compact grid. All measurements remain native."""
    uv, rays, d = tiles(ev, cam)
    # planes.candidates and partition use a legacy 60x80 topology grid
    # with an 8px cell pitch. Divide only the integer addresses for that
    # labelling operation, never the coordinates used by a physical test.
    topo = uv // 2
    walls = []
    for ids in planes.candidates(topo, rays, d):
        try:
            walls.append((ids, planes.confirm(ids, uv, rays, d, ev, cam)))
        except measure.NUMERIC:
            continue
    if len(walls) == 1:
        return discover_roof.find(walls[0][1], uv, rays, d, ev, cam)
    need(2 <= len(walls) <= 12, "unresolved_uprights")

    def check(ids, _grid, rays, depth, evidence, camera):
        return planes.confirm(ids, uv, rays, depth, evidence, camera)

    merged = planes.partition(walls, topo, rays, d, ev, cam, verify=check)
    options = []
    for a, b in combinations(merged, 2):
        try:
            options.append((planes.upright(a, b, cam), a, b))
        except measure.NUMERIC:
            continue
    need(len(options) == 1, "unresolved_uprights")
    chart, a, b = options[0]
    q, mask = ev.observed
    columns = uprights.accumulate(chart, q, mask)
    hits = []
    for row in facets.hypotheses(chart, ev.eyes, columns):
        try:
            planes.association(row[2], a, b, cam)
            hits.append(bootstrap.evaluate(chart, q, mask, ev.eyes, columns, row))
        except measure.NUMERIC:
            continue
    model, _, _ = track_seed.adjudicate(hits, frames, cam)
    planes.association(model, a, b, cam)
    return chart, dict(model, method="facets"), dict(source="walls_only", floor_observed=False)
