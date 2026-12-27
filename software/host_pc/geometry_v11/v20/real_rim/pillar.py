"""Measured vertical strips nominate candidate contours, never a known box.

An isolated silhouette in the full camera image is unnecessary. Proposals
are obtained before any of the old model adjustment or selection routines.
"""
from collections import Counter

import numpy as np

from ... import field_corner, field_face, field_lid, field_solve, measure
from ...field_lab import rim, top
from ...joint import facets, lines, uprights
from ...optics import bootstrap, projective
from ...panels import need
from ...v19 import cold_seed
from .. import hd_probe
from ..perimeter import solve
from . import VGA, anchored_to_floor, refused

ARMS = ("column", "rigid")


def top_arms(chart, eyes, cloud, wall, data, search):
    """Three signed heights and a measured front supply the *unfitted* starts."""
    finder = search if search else field_face
    heights = finder.horizontals(chart, eyes, wall)
    bases = [(v, s) for v, s in heights if abs(v) < .09*wall.height and s > 1.5]
    upper = [(v, s) for v, s in heights if .75*wall.height < v < 1.32*wall.height and s > 1.5]
    need(bases and upper, "no_bottom_and_fold")
    v, a = min((k for k in bases if k[1] >= .65*bases[0][1]), key=lambda k: abs(k[0]))
    fold, b = upper[0]
    foot, level = chart.h-v, chart.h-fold
    top.extent(chart, cloud, field_lid.Model(wall, foot, level, 0.))
    for rear, c in rim.rear_candidates(chart, eyes, wall, level):
        try:
            model = field_lid.Model(wall, foot, level, rear)
            box = model.box(chart)
            proof = top.roof_patch(chart, data, box)
        except measure.NUMERIC:
            continue
        yield min(a, b, c)*proof["fraction"], box


def nominate(view):
    chart = cold_seed.prepare(view.chart, view.ev.eyes)
    search, side = cold_seed.probes(chart)
    data = view.ev.observed
    q, ok = data
    y, x = np.nonzero(ok)
    u, v, a = chart.chart(np.column_stack((x, y)), q[y, x]/64.)
    rise = chart.h*a/chart.B-v
    cloud = field_corner.Cloud(u, v, a, rise).select((rise > 7.) & (v > 0.) & (a > 0.))
    lids = []
    try:
        for wall, _ in bootstrap.proposals(chart, view.ev.eyes, cloud, probes=search):
            try:
                lids.extend(top_arms(chart, view.ev.eyes, cloud, wall, data, search))
            except measure.NUMERIC:
                continue
    except measure.NUMERIC:
        pass
    try:
        columns = (side or uprights).accumulate(chart, q, ok)
        walls = [(merit, box) for merit, _, box, _ in
                 (side or facets).hypotheses(chart, view.ev.eyes, columns)]
    except measure.NUMERIC:
        columns, walls = None, []
    return cloud, columns, dict(top=lids, walls=walls)


def floor_start(view, seed):
    # Put each foot on the measured plane. Keep the observed upper edge.
    n = view.ground.n
    need(np.allclose(seed.axes[0], n, atol=1.e-6), "initial_up")
    offset = seed.points()[0]@n+view.ground.h
    size = seed.side+np.array([offset, 0., 0.])
    need(size.min() > 1., "seed_below_support")
    return projective.Pose(seed.center-.5*offset*n, seed.axes, size, seed.cam)


def to_lid(chart, pose):
    """Reduce a fit to its measured wall and check the implied full roof."""
    pts = pose.points()
    xy = pts[[0, 2]]@np.stack([chart.u, chart.t]).T
    x = chart.F*xy[:, 0]/xy[:, 1]
    d = chart.F*chart.B/xy[:, 1]
    need(x[1] > x[0]+1., "no_front_orientation")
    slope = (d[1]-d[0])/(x[1]-x[0])
    wall = field_face.Plane(slope, d[0]-x[0]*slope, x[0], x[1], pose.side[0], 0.)
    _, depth = wall.axes(chart)
    foot = -pts[0]@chart.n
    fold = -pts[1]@chart.n
    return field_lid.Model(wall, foot, fold, fold*depth/(depth+pose.side[2]))


def checked(view, frames, family, pose, cloud, columns, merit):
    """Check visibility, continuation, texture-trap and eight Q6 witnesses."""
    result = view.verify(frames, pose)
    chart, ev = view.chart, view.ev
    xy = pose.points()
    if family == "top":
        lid = to_lid(chart, pose)
        top.extent(chart, cloud, lid)
        field_lid.overrun(chart, cloud, lid)
        support = field_lid.support(chart, cloud, lid)
        top.terminated(chart, ev.eyes, lid)
        roof = top.roof_patch(chart, ev.observed, result)
        field_solve.witness(xy, frames, chart.cam, faces=("left", "top"))
        score = merit*roof["fraction"]/(.2+support["front_median_px"])
        return result, dict(score=float(score))
    outline = facets.outlines(chart, ev.eyes, result)
    extra = facets.continuation(chart, columns, xy)
    need(max(extra) <= 4, "wall_continues")
    need(outline["boundary"] > .28 and outline["corner"] > .25 and
         outline["short_arc"] > .15 and outline["fold"] > .12, "broken_outline")
    flat = facets.flat_challenge(chart.cam, xy, *ev.observed)
    field_solve.witness(xy, frames, chart.cam)
    score = outline["score"]**2*np.sqrt(outline["fold"])*merit**.20
    score /= (.20+flat["solid_px"])*(1.+.13*sum(extra))
    return result, dict(score=float(score), flat_test=flat)


def choose(hits):
    """A disagreement between plausible supported boxes is a veto."""
    models = {}
    for family, group in hits.items():
        if not group:
            continue
        winner = field_lid.choose if family == "top" else facets.choose
        models[family] = winner(sorted(group, key=lambda r: -r[1]["score"]))[0]
    if len(models) == 2:
        a, b = models["top"], models["walls"]
        need(max(abs(np.log(np.asarray(a["dims"])/b["dims"]))) <= np.log(1.08) and
             np.linalg.norm(np.asarray(a["xyz"])-b["xyz"]) <= .03*a["rig_range_mm"],
             "competing_methods")
    return models["top"] if "top" in models else models["walls"]


def starts(seeds, cam):
    """Bound search by distinct optical configurations, not by physical size."""
    seen = []
    for merit, box in sorted(seeds, key=lambda row: -row[0]):
        xy = np.asarray(box["corners"])
        uv = lines.projection(xy, cam)
        if any(np.linalg.norm(uv-p, axis=2).max() < 1.5 for p in seen):
            continue
        try:
            hd_probe.geometry(box, cam)
            pose = projective.Pose.read(xy, cam)
        except measure.NUMERIC:
            continue
        seen.append(uv)
        yield pose, merit
        if len(seen) == 3:
            break


def propose(frames, cam):
    try:
        return measure_view(VGA(frames, cam), frames)
    except measure.NUMERIC as exc:
        return {arm: refused(exc) for arm in ARMS}


def measure_view(view, frames):
    try:
        cloud, columns, seeds = nominate(view)
    except measure.NUMERIC as exc:
        return {arm: refused(exc) for arm in ARMS}
    hits = {arm: {k: [] for k in seeds} for arm in ARMS}
    veto = {arm: Counter() for arm in ARMS}
    for family, items in seeds.items():
        for seed, merit in starts(items, view.cam):
            for arm in ARMS:
                try:
                    if arm == "rigid":
                        model = anchored_to_floor(view, floor_start(view, seed))
                    else:
                        model = solve.refine(view, seed, "folds")[0]
                    answer = checked(view, frames, family, model, cloud, columns, merit)
                    hits[arm][family].append(answer)
                except measure.NUMERIC as exc:
                    veto[arm][refused(exc)["reason"]] += 1
    result = {}
    for arm in ARMS:
        try:
            reason = veto[arm].most_common(1)
            need(any(hits[arm].values()), reason[0][0] if reason else "no_vertical_candidates")
            result[arm] = choose(hits[arm])
        except measure.NUMERIC as exc:
            result[arm] = refused(exc)
    return result
