"""Offline-only, label-free alternative first model for the E97 experiment.

Call candidates(initial, frames, cam, trace) with the unchanged result of
acquire.cold, its eight immutable VGA planes, matching rectified calibration,
and a separate empty dictionary. Two independently scored outputs, each a
measure.geometry dict with method or a {'reason': ...} refusal:

  rays       fixed Q6 + paired optical transitions + signed occupancy
  transfer   identical, adding cross-eye planar texture contradictions and
             requiring distinctive texture in both independent exposures.

No baseline mixing or per-example selection. All physical support limits
are measured again. Coarse pose only nominates the domain and donors; this
is not an override of a local update limit. No connection, hardware access,
archive reads, case identifiers, physical size presets or label lookup.
"""
from time import perf_counter
from types import SimpleNamespace

import cv2
import numpy as np
from udp_contest_v9 import DTYPE
from geometry_v11 import measure, panels
from geometry_v11.joint import current, lines
from geometry_v11.optics.projective import Pose
from geometry_v11.panels import need
from geometry_v11.quality import solid_evidence, visibility
from geometry_v11.v19 import discover_compact

import solid_ray_geometry as geo
import solid_ray_profile as rim


METHODS = ("rays", "transfer")


def _validate(state, frames, cam, opened):
    need(len(frames) == 8 and all(not f.flags.writeable and f.dtype == DTYPE and
         f.shape == (480, 640) for f in frames), "read_only_burst")
    need(all(np.isfinite(cam[k]) and cam[k] == state.chart.cam[k]
             for k in ("fx", "fy", "cx", "cy", "d_cx", "baseline_mm")), "unrelated_camera")
    need(len(state.evidence.items) == 3 and
         all(np.shares_memory(state.evidence.items[k], frames[j])
             for k, j in enumerate((7, 3, 7))), "unrelated_evidence")
    if opened:
        need(state.proposal.get("method") == "facets", "not_open")
    else:
        need(state.trace.get("floor_observed") is True, "unobserved_floor")
        # The archived E97 cold solver also names a measured-floor
        # upright solution 'facets'. Only accept this branch with the
        # independent floor above and both previously supported walls.
        need(state.proposal.get("method") in ("top", "walls", "facets"), "unknown_family")
        if state.proposal["method"] == "facets":
            need({1,2} <= set(state.engine.patch.supported), "missing_native_walls")
    need(not state.proposal.get("review", {}).get("applied"), "require_unreviewed_seed")
    seed = Pose.read(state.proposal["corners"], cam)
    need(np.array_equal(state.engine.start, seed.points()) or
         np.allclose(state.engine.start, seed.points(), atol=.02, rtol=0.), "unrelated_seed")
    return seed


def _floor(shot, chart, seed):
    """Independent exterior floor witness, not an object-size prior.

    Never call a missing or weak floor outside the proposed solid a clear
    ray. The measured floor from cold still applies in this case.
    """
    cam = seed.cam
    fb = cam["fx"]*cam["baseline_mm"]
    outside = ~geo.inside(shot.xy, _hull(seed), -5.5)
    predicted = -fb/chart.h*(shot.ray@chart.n)
    see = shot.ok & outside & (predicted > 1.) & (abs(predicted-shot.obs) < .75)
    if see.sum() < 32 or len(np.unique(shot.cells[see])) < 12:
        return None
    if np.ptp(shot.xy[see, 0]) < .45*np.ptp(panels.project(seed.points(), cam)[:, 0]):
        return None
    value = fb*(shot.ray[see]@chart.n)/shot.obs[see]
    center = float(np.median(value))
    mad = float(np.median(abs(value-center)))
    return center, mad


def _hull(pose):
    xy = panels.project(pose.points(), pose.cam)
    return cv2.convexHull(xy.astype("f")).reshape(-1, 2).astype(float)


def _contact(floors, pose, chart, trace):
    pitch = pose.displacement()
    lower = float(pose.points()[0]@pose.axes[0])
    delta = abs(chart.h+lower)/pitch
    trace["contact_error_scale_px"] = float(delta)
    need(delta < 4., "floor_disagreement")
    if all(f is not None for f in floors):
        for p, spread in floors:
            need(abs(lower-p) < max(2.*pitch, 3.*spread), "exterior_floor_disagrees")


def _first(shot, axes, cuts, cam):
    """Left camera and independent right-camera slab occlusion.
    Every hit must map to the same front plane, at the same physical point.
    """
    direction = shot.ray@axes.T
    hit, z, side = geo.intersect(direction, cuts)
    pred = (cam["fx"]*cam["baseline_mm"])/z
    other = shot.xy.astype(float)
    other[:, 0] -= pred+cam["d_cx"]
    # Right intrinsics have their own principal point. In normalized rays
    # this reduces to subtracting exactly the physical baseline over Z.
    right = direction-(cam["baseline_mm"]/z)[:, None]*axes[:, 0]
    valid, zr, far = geo.intersect(right, cuts, axes[:, 0]*cam["baseline_mm"])
    shared = hit & valid & (side == far) & (other[:, 0] >= 4.) & (other[:, 0] < 636.)
    shared &= np.isclose(z, zr, rtol=1.e-7, atol=1.e-6)
    return pred, shared, side, other


def _open_span(points, cam):
    uv = lines.projection(points[:6], cam)
    need((uv > 4.).all() and (uv < [636., 476.]).all(), "clipped_open_walls")
    rise = uv[:, 1]-uv[:, 0]
    direction = uv[:, [2, 4]]-uv[:, 0:1]
    area = (rise[:, None, 0]*direction[..., 1]-rise[:, None, 1]*direction[..., 0])
    need(np.all(rise[:, 1] < 0.) and np.all(np.prod(area, axis=1) < 0.) and
         np.all(abs(area) > 12.*np.linalg.norm(rise, axis=1)[:, None]), "edge_on_open_wall")


def _audit(lookup, pose, axes, cuts, donors, trace):
    shot = lookup.shot
    cam = pose.cam
    uv = lines.projection(pose.points(), cam)
    pred, shared, first, right = _first(shot, axes, cuts, cam)
    observed = []
    textured = set()
    trace.append(observed)
    facing = lines.facing(pose.points(), cam)
    need(all(facing[end, i] for i, end in donors.items()), "invisible_anchor")
    for i in range(3):
        if not facing[:, i].any():
            continue
        end = int(facing[1, i])
        bit = lines.BITS[i]
        a, b = lines.BITS[lines.BITS != bit]
        quad = end*bit+np.array([0, a, a+b, b])
        use = (shared & (first == i) & geo.inside(shot.xy, uv[0, quad], 5.5)
               & geo.inside(right, uv[1, quad], 5.5) & shot.ok)
        ids = np.flatnonzero(use)
        stats = dict(axis=int(i), hits=int(len(ids)), donor=i in donors)
        observed.append(stats)
        if i not in donors and len(ids) < 10:
            continue
        need(len(ids) >= 10, "no_common_interior")
        err = shot.obs[ids]-pred[ids]
        med = float(np.median(abs(err)))
        supported = abs(err) <= .45
        support_count = len(np.unique(shot.cells[ids[supported]]))
        stats.update(residual_px=med, stationary_cells=support_count)
        if i in donors:
            need(med <= .28 and support_count >= 4 and supported.mean() >= .64,
                 "unsupported_finite_face")
        free = err < -.52
        closer = err > np.maximum(1.25, .08*pred[ids])
        stats.update(free=float(free.mean()), nearer=float(closer.mean()))
        # A coherent layer in either direction is not a licence to resize.
        # The production visibility test below is additional and mandatory.
        for bad, reason in ((free, "ray_through_solid"), (closer, "closer_layer")):
            if bad.sum() < 6:
                continue
            cells, reverse, n = np.unique(shot.cells[ids], return_inverse=True, return_counts=True)
            marked = np.bincount(reverse.ravel()[bad], minlength=len(cells))
            bad_cells = ((marked >= 2) & (marked > .5*n)).sum()
            need(bad.mean() < .12 and bad_cells <= max(2, .045*len(n)), reason)
        if i not in donors:
            continue
        # Only clearly identifiable texels on a physically common face.
        test = ids[supported]
        agreement, _ = lookup.query(test, i, axes, cuts[end, i], cam)
        good_cells = len(np.unique(shot.cells[test[agreement]]))
        stats["transfer_cells"] = good_cells
        if good_cells >= 4 and agreement.sum() >= 8:
            textured.add(i)
    return textured


def _install(state, frames, pose, opened):
    """Full native installation, including independent temporal and scene vetoes."""
    family = state.proposal["method"]
    model = dict(measure.geometry(pose.side[[1, 2, 0]], pose.points(), pose.cam), method=family)
    chart, ev = state.chart, state.evidence
    if state.zones is not None:
        state.zones.disjoint(model)
    eyes = ev.eyes
    if opened:
        from geometry_v11 import field_solve
        from geometry_v11.joint import bundle, facets
        from geometry_v11.v19 import flank
        points = pose.points()
        _open_span(points, pose.cam)
        raw = bundle.quantized_observations(pose.cam, points, *ev.observed)
        need(min(raw.counts[1:]) >= 6, "sparse_side")
        flat = facets.flat_challenge(pose.cam, points, *ev.observed)
        need(flat["gain_px"] > 2./64., "printed_panel")
        tests = facets.outlines(chart, ev.eyes, model)
        need(tests["fold"] > .12 and tests["corner"] > .25 and tests["short_arc"] > .15,
             "unconfirmed_end")
        field_solve.witness(points, frames, pose.cam)
        eyes = flank.lightcurve(ev.eyes)
    engine = current.Refit(chart, eyes, *ev.observed, model)
    discover_compact.temporal_conflict(ev, engine)
    visibility.check(frames, pose.cam, model)
    solid_evidence.check(model, pose.cam, eyes, ev.observed, refit=engine)
    if state.trace.get("source") == "measured_compact":
        discover_compact.recheck(model, chart, ev, frames)
    if opened:
        # No independent support-plane observation. The other two vertices
        # are only for internal falsification, never geometry for release.
        return dict(method="diagnostic_open_faces", corners=model["corners"][:6],
                    diagnostic_only=True, floor_observed=False, accuracy_verified=False)
    return model


def candidates(state, frames, cam, trace):
    """Return both estimators; missing evidence is explicit and never imputed."""
    return _solve(state, frames, cam, trace, opened=False)


def _inspect_open(shots, seed, trace):
    """Record optical identifiability even when an open face lacks native
    coverage. Descriptive numbers here are never fed back to the search.
    """
    cam = seed.cam
    fb = cam["fx"]*cam["baseline_mm"]
    uv = lines.projection(seed.points(), cam)
    trace["open_wall"] = []
    for i, bit in ((1, 4), (2, 2)):
        # The face normal to i contains the edge specified by *the other*
        # horizontal bit. Report projected widths normal to the common fold.
        side = uv[:, bit]-uv[:, 0]
        rise = uv[:, 1]-uv[:, 0]
        normal = rise[:, [1, 0]]*[1., -1.]/np.linalg.norm(rise, axis=1)[:, None]
        span = abs((normal*side).sum(1))
        quad = uv[0, [0, 1, bit+1, bit]]
        a = seed.axes[i]
        p = float(seed.points()[0]@a)
        halves = []
        for shot in shots:
            core = geo.inside(shot.xy, quad, 5.5)
            ids = np.flatnonzero(shot.ok & core)
            record = dict(core_sites=int(core.sum()), native_sites=len(ids),
                          cells=int(len(np.unique(shot.cells[ids]))))
            if len(ids):
                error = abs(shot.obs[ids]-fb/p*(shot.ray[ids]@a))
                yes, no = geo.texture(shot, ids, a, p, cam)
                record.update(median_px=float(np.median(error)),
                              p90_px=float(np.percentile(error, 90.)),
                              inliers=float(np.mean(error <= .45)),
                              agreement=int(yes.sum()), contrary=int(no.sum()))
            halves.append(record)
        trace["open_wall"].append(dict(normal=i, endpoint_bit=bit, width_px=span.tolist(),
                                      halves=halves))
    trace["open_edges"] = []
    ids = ((0, 1), (2, 3), (4, 5), (0, 2), (1, 3), (0, 4), (1, 5))
    for a, b in ids:
        t = np.linspace(.14, .86, 39)[:, None]
        v = seed.points()
        u = lines.projection(v[a]+(v[b]-v[a])*t, cam)
        vec = uv[:, b]-uv[:, a]
        n = vec[:, [1, 0]]*[-1., 1.]/np.maximum(.01, np.linalg.norm(vec, axis=1))[:, None]
        d = n[:, None]*1.25
        inside = ((u > 3.) & (u < [636., 476.])).all((0, 2))
        halves = []
        if inside.sum() >= 10:
            for shot in shots:
                l, r = np.array([lines.sample(im, q+h)-lines.sample(im, q-h)
                                 for im, q, h in zip(shot.eye, u, d)])[:, inside]
                strong = np.minimum(abs(l), abs(r)) >= 4.
                halves.append(dict(median_dn=[float(np.median(abs(g))) for g in (l, r)],
                                   paired=float(np.mean(strong & (l*r > 0.))),
                                   reversed=float(np.mean(strong & (l*r < 0.)))))
        trace["open_edges"].append(dict(edge=[a, b], halves=halves))


def open_candidates(ev, frames, cam, raw, trace, *, zones=None):
    """Diagnostic-only companion for the very same burst as flank.solve.

    raw is its box dict, engine.start, or the six open vertices in order.
    No support plane is invented. The internal opposite corner is simply
    the algebraic closure of the *nomination*, never an extra observation.
    No dimensions, full box geometry or release token leave this interface.
    """
    try:
        points = np.asarray(raw["corners"] if isinstance(raw, dict) else raw, float)
        need(points.shape in ((6, 3), (8, 3)), "open_vertex_count")
        p = points[:6]
        need(np.isfinite(p).all() and p[:, 2].min() > 60., "invalid_open_vertices")
        fill = p[2:4]+p[4]-p[0]
        v = np.vstack((p, fill))
        seed = Pose.read(v, cam)
        facing = lines.facing(v, cam)
        need(facing[0, 1:].all() and not facing[:, 0].any(), "not_two_open_walls")
        need(abs(seed.axes[0]@[0., -1., 0.]) > .9 and seed.axes[0, 1] < 0.,
             "unresolved_open_upright")
        uv = lines.projection(v[:6], cam)
        need((uv > 4.).all() and (uv < [636., 476.]).all(), "clipped_open_walls")
        chart = SimpleNamespace(n=seed.axes[0], cam=cam)
        engine = SimpleNamespace(start=v, patch=SimpleNamespace(supported=(1, 2)))
        state = SimpleNamespace(chart=chart, evidence=ev, engine=engine, zones=zones,
                                proposal=dict(method="facets", corners=v),
                                trace=dict(floor_observed=False))
        return _solve(state, frames, cam, trace, opened=True)
    except measure.NUMERIC as exc:
        trace.update(reason=str(exc)[:72], floor_observed=False, diagnostic_only=True)
        return {key: dict(reason=trace["reason"]) for key in METHODS}


def _solve(state, frames, cam, trace, *, opened):
    need(trace is not state.trace, "use_private_diagnostics")
    start = perf_counter()
    out = {}
    try:
        seed = _validate(state, frames, cam, opened)
        family = state.proposal["method"]
        eligible = tuple(sorted(map(int, state.engine.patch.supported)))
        trace.update(nominated_family=family, nominated_faces=list(eligible),
                     floor_observed=not opened, diagnostic_only=opened)
        shots = [geo.samples(state.evidence, frames, seed, k) for k in (1, 2)]
        chart = state.chart
        if opened:
            _inspect_open(shots, seed, trace)
            _open_span(seed.points(), cam)
        axes, initial, donors = geo.donors(shots, seed, chart, family, trace, eligible)
        trace["confirmed_faces"] = sorted(donors)
        floors = [] if opened else [_floor(shot, chart, seed) for shot in shots]
        lookups = [geo.TextureLookup(shot) for shot in shots]
        trace["local_floor_halves"] = sum(v is not None for v in floors)
        paths = {}
        for k in range(3):
            strips = rim.bands(lookups, axes, initial, donors, k, cam)
            for end in (0, 1):
                if donors.get(k) == end:
                    continue
                trace["proposing"] = [k, end]
                paths[k, end] = rim.profile(shots, axes, initial, donors, k, end, cam, strips)
        trace.pop("proposing", None)
        trace["proposal_ms"] = 1.e3*(perf_counter()-start)
    except measure.NUMERIC as exc:
        trace.update(reason=str(exc)[:72], elapsed_ms=1.e3*(perf_counter()-start))
        return {name: dict(reason=trace["reason"]) for name in METHODS}
    # Reusing a completed, identical installation avoids running the same
    # admission on the same bytes twice. Texture still has its own veto.
    certified = {}
    for mode, name in enumerate(METHODS):
        lane = trace[name] = dict(boundaries={})
        try:
            cut = initial.copy()
            for (k, end), path in paths.items():
                detail = lane["boundaries"][f"{k}_{end}"] = {}
                cut[end, k], speed = rim.choose(path, end, mode, detail)
                detail["movement_px"] = float((cut[end, k]-initial[end, k])*speed)
            pose = geo.pose_for(cam, axes, cut)
            if not opened:
                _contact(floors, pose, chart, lane)
            key = cut.tobytes()
            if key not in certified:
                rim.finite_edges(shots, axes, cut, donors, paths, cam)
                audits = lane["visible"] = []
                texture = set.intersection(*(_audit(l, pose, axes, cut, donors, audits)
                                             for l in lookups))
                certified[key] = (_install(state, frames, pose, opened), texture, audits)
            model, texture, lane["visible"] = certified[key]
            lane["common_transfer_faces"] = sorted(texture)
            need(not mode or texture, "no_distinct_transfer")
            lane["applied"] = True
            out[name] = dict(model)
        except measure.NUMERIC as exc:
            lane.update(applied=False, reason=str(exc)[:72])
            out[name] = dict(reason=lane["reason"])
    trace["elapsed_ms"] = 1.e3*(perf_counter()-start)
    return out
