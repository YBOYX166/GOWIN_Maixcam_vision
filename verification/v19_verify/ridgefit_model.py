"""A separate finite-line estimator with explicitly separated nominations."""
from collections import Counter
from itertools import product

import numpy as np

from geometry_v11 import measure
from geometry_v11.joint import current, lines
from geometry_v11.optics import projective as pg
from geometry_v11.panels import need
from geometry_v11.quality import slabs, visibility, solid_evidence
from geometry_v11.v19 import acquire, discover_compact, refine

from ridgefit_graph import detect, ladders, pairs
from ridgefit_solve import fit


def coarse(proposal):
    """Discard all correspondence, pose and edge information at the entry."""
    result = []
    for key in ("left", "right"):
        points = np.asarray(proposal[key])
        a = (32*np.floor((points.min(0)-16.)/32.)).clip(0).astype(int)
        b = (32*np.ceil((points.max(0)+16.)/32.)).clip(0, [640, 480]).astype(int)
        result.append(tuple(map(int, np.r_[a, b-a])))
    return result


def indexing(candidate, reference):
    """Only a permutation of the same eight measured corners. No position update."""
    uv = lines.projection(reference.points(), reference.cam)
    choices = []
    for swap, u, v in product((False, True), (-1., 1.), (-1., 1.)):
        ids = [0, 2, 1] if swap else [0, 1, 2]
        axes = candidate.axes[ids]*np.array([1., u, v])[:, None]
        pose = pg.Pose(candidate.center, axes, candidate.side[ids], candidate.cam)
        moved = np.linalg.norm(lines.projection(pose.points(), pose.cam)-uv, axis=-1)
        choices.append((float(moved.max()), pose))
    return min(choices, key=lambda a:a[0])


def infer(eyes, rects, ev, chart, audit):
    """Only independently supported regions, never nominal vertices or yaw."""
    detected = [detect(image, roi) for image, roi in zip(eyes, rects, strict=True)]
    graphs = [ladders(edges) for edges in detected]
    audit.update(lines=[len(g) for g in detected], graphs=[len(g) for g in graphs],
                 complete=[sum(None not in q.ids for q in g) for g in graphs])
    need(all(graphs), "missing_adjacent_faces")
    count = 0
    rejected = Counter()
    accepted = []
    for pair in pairs(*graphs):
        count += 1
        try:
            pose, proof = fit(pair, chart, ev)
            corners = pose.points()
            measure.geometry(pose.side[[1, 2, 0]], corners, chart.cam)
            solid_evidence.outside({"corners":corners}, chart.cam, ev.observed)
            need(proof["span_log_sensitivity"].max() <= np.log(1.08), "uncertain_span")
            need(max(np.max(e) for e in proof["native_halves"]) <= .28, "weak_native_faces")
            # A missing crossbar must be directly observed in the other eye.
            # The unmatched terminal remains uncertain along the observed post.
            n = sum(q.ids.count(None) for q in pair)
            proof["open_ends"] = n
            accepted.append((n, proof["end_cost"], pose, proof))
        except measure.NUMERIC as exc:
            rejected[str(exc)[:72]] += 1
    audit.update(paired=count, rejected=dict(rejected), retained=len(accepted))
    need(count, "no_consistent_stereo_graph")
    need(accepted, "unconfirmed_stereo_graph")
    accepted.sort(key=lambda it:it[:2])
    _, _, result, info = accepted[0]
    for _, _, candidate, _ in accepted[1:]:
        maximum, alt = indexing(candidate, result)
        need(maximum <= 4. and abs(np.log(alt.side/result.side)).max() <= np.log(1.08),
             "conflicting_stereo_graphs")
    audit["fit"] = info
    return result


def solve(state, frames, audit):
    need(len(frames) == 8, "missing_burst")
    for frame in frames:
        for key in ("raw_left", "raw_right"):
            dark, dim, *_ = measure.check_signal(frame[key], frame[key], False)
            need(not (dark or dim), "poor_signal")
    need(state.trace.get("floor_observed") and state.zones is None, "no_static_floor")
    ev, chart = state.evidence, state.chart
    measured = infer(ev.eyes, coarse(state.proposal), ev, chart, audit)
    fresh = measure.geometry(measured.side[[1, 2, 0]], measured.points(), chart.cam)
    audit["unreleased"] = dict(fresh, decision="independent_line_estimate")
    # Only here may we inspect the cold anchor and reindex the points.
    seed = state.proposal
    initial = pg.Pose.read(seed["corners"], chart.cam)
    maximum, candidate = indexing(measured, initial)
    audit["old_shift_px"] = maximum
    need(maximum <= 4., "outside_original_radius")
    system = slabs.preparation(chart, ev.eyes, *ev.observed, seed, photometry=False)
    before = float(np.median(abs(system.data.error(initial.points(), chart.cam))))
    objective = refine._cost(system, initial)
    model, guard = refine._admit(system, candidate, seed, dict(before=before, objective=[objective]*2))
    engine = current.Refit(chart, ev.eyes, *ev.observed, model)
    visibility.check(frames, chart.cam, model)
    solid_evidence.check(model, chart.cam, ev.eyes, ev.observed, refit=engine)
    trace = {}
    acquire.half_check(trace, ev, engine, review=True)
    if state.trace.get("source") == "measured_compact":
        discover_compact.recheck(model, chart, ev, frames)
    audit["release"] = guard
    return dict(model, decision="stereo_line_graph")
