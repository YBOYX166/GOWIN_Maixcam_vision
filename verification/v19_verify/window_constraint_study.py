"""Offline, relative plane displacements on an already admitted solid.

No user metadata, dimensions, distances, pooling across objects, or empirical
scale factors. The prior solid chooses visible faces and their tangent axes.
A separate held-out response comparison is mandatory on each face we move.
It never selects a solver. Reverse is a signed control with exactly the same
eligible apertures and the same geometric feasibility tests as its forward arm.

The caller is responsible for original wire/CRC and burst identity proofs,
then for repeating all visibility, motion, measured-surface, temporal and
compact vetoes. A numerical proposal here is never a release or a new anchor.
"""
from dataclasses import dataclass

import numpy as np

from geometry_v11 import measure
from geometry_v11.joint import lines
from udp_contest_v9 import DTYPE
import zncc_window_model as z


MODES = ("window", "gradient", "reverse_window", "reverse_gradient")
HALF_CODE = .5/64.
# A finite-window displacement must remain local to a single integer basin.
MAX_BASIN = .5
MAX_SHIFT = 1.   # one image lattice pitch in either eye, not a step size


class _Conflict(Exception):
    pass


def _need(ok, code):
    if not ok:
        raise _Conflict(code)


def _checked_input(frames, state):
    trace, seed = state.trace, state.proposal
    _need(trace.get("refinement") == "refine" and "review" in trace, "not_reviewed")
    _need(trace.get("floor_observed") is True, "unobserved_floor")
    _need(seed.get("method") in ("walls", "top", "facets") and "reason" not in seed, "not_solid")
    if seed["method"] == "facets":
        # The measured-floor two-wall *solid* uses this same family name
        # as a transient two-face sketch. Never accept a sketch on its name.
        from geometry_v11.v19.acquire import Initial
        _need(type(state) is Initial and trace.get("source") == "measured_floor"
              and "half_check" in trace and "dims" in seed and len(seed.get("corners", [])) == 8
              and seed.get("accuracy_verified") is False, "unconfirmed_facets")
    cam = state.chart.cam
    _need(all(np.isfinite(cam[k]) and cam[k] == state.engine.cam[k] for k in measure.PARAMS)
          and min(cam["fx"], cam["fy"], cam["baseline_mm"]) > 0., "camera")
    points = np.asarray(seed["corners"], float)
    _need(np.array_equal(state.engine.start, points) and state.engine.family == seed["method"],
          "unrelated_refit")
    base = measure.geometry(seed["dims"], points, cam, seed["xyz"])
    _need(all(np.allclose(base[k], seed[k], rtol=0., atol=1.e-6) for k in ("left", "right")),
          "projection")
    _need(len(frames) == 8 and all(type(f) is np.ndarray and f.dtype == DTYPE and
          f.flags.c_contiguous and not f.flags.writeable and f.shape == z.SIZE for f in frames)
          and not any(np.shares_memory(frames[i], frames[j])
                      for i in range(8) for j in range(i)), "burst_layout")
    ev = state.evidence
    # These are the actual references retained in native.Evidence and
    # burst_fast.Kernel.votes. They cannot by themselves authenticate a wire.
    _need(len(ev.items) == 3 and all(np.shares_memory(a, frames[t])
          for a, t in zip(ev.items, (7, 3, 7), strict=True)), "burst_binding")
    for eye, name in enumerate(("left", "right")):
        sums = np.zeros(z.SIZE, "u2")
        for f in frames:
            sums += f[name]
        _need(np.array_equal((sums+3+((sums >> 3) & 1)) >> 3, ev.eyes[eye]), "burst_luma")
    q, stable = ev.observed
    _need(q.shape == stable.shape == z.SIZE and q.dtype == np.dtype("<u2")
          and stable.dtype == bool, "burst_votes")
    if state.zones is not None:
        state.zones.disjoint(seed)
    up = np.asarray(state.chart.n, float)
    axes = lines.basis(points)[0]
    _need(up.shape == (3,) and np.allclose(up@up, 1.) and up[1] < 0. and
          np.isfinite(state.chart.h) and state.chart.h > 0. and up@axes[0] > .97,
          "floor_conflict")
    return points, cam


def _stable(state, frames, cells):
    # Validate the frozen native order statistic and support of these
    # centers. Never use a proposal's residual to select or discard points.
    q, stable = state.evidence.observed
    y, x = cells.y, cells.x
    votes = np.stack([f["disp_q"][y, x] for f in frames]).astype("i4")
    conf = np.stack([f["conf"][y, x] for f in frames])
    strong = (votes > 0) & (votes < 6144) & ((conf & 0xd2) == 0xc2)
    votes[~strong] = 65535
    median = np.sort(votes, axis=0)[strong.sum(0)//2, np.arange(len(x))]
    support = (abs(votes-median) <= 24).reshape(2, 4, len(x)).sum(1)
    held = (median < 65535) & (support.min(0) > 0) & (support.sum(0) >= 3)
    if state.zones is not None:
        held &= ~state.zones.excluded[y, x].astype(bool)
    _need(np.array_equal(median, q[y, x]) and np.array_equal(held, stable[y, x]),
          "unrelated_votes")
    return held


def _inside(points, center):
    hull = z._hull(points)
    if len(hull) < 3:
        return False
    sides = np.roll(hull, -1, axis=0)-hull
    rel = center-hull
    return bool(np.all(sides[:, 0]*rel[:, 1]-sides[:, 1]*rel[:, 0] > 0.))


def _fold(cells, cam, model, t, parity):
    """A complete held-out forward and refit comparison, never frame count."""
    record = z._validate(cells, cam, t, parity)
    train = z._rows(cells, cam, t, parity)
    pair = record.get("gradient_pair", {})
    if model == "window":
        if record["status"] != "consistent" or record["common"] != record["test_rows"]:
            return None
    elif pair.get("status") != "available" or pair["common"] != record["test_rows"]:
        return None
    fits, _ = z._models(train)
    if model == "gradient":
        # Gradient is the preselected independent control. Do not condition
        # its denominator or success on the sampled-luma renderer.
        test = z._rows(cells, cam, 1-t, 1-parity)
        p = fits["center"][0]
        signal = test.mu@p[1:]
        sign = z._signs(test, test.design@p, signal, np.zeros(len(signal)),
                        np.ones(len(signal), bool))
        if not (sign.get("observed_px", 0.) > 0. and
                pair["gradient"]["mae_px"] < min(pair["center"]["mae_px"], pair["reverse"]["mae_px"])
                and pair["refit"]["mae_px"] < pair["center"]["mae_px"]):
            return None
    return fits["center"][0], fits[model][0]


@dataclass(frozen=True)
class _Move:
    key: str
    normal: np.ndarray
    selected: np.ndarray
    amount: float
    cells: object


def _difference(pair, point, cam, normal):
    """Metric shift along the EXISTING outward normal, at one supported ray."""
    ray = np.array([point[0]/cam["fx"], point[1]/cam["fy"], 1.])
    incidence = float(normal@ray)
    # The entire angular aperture must stay in the same visible half-space.
    radius = abs(normal[0])*(z.RADIUS+.5)/cam["fx"]+abs(normal[1])*5.5/cam["fy"]
    _need(incidence < -radius, "grazing")
    base, revised = pair
    for p in pair:
        axis = np.array([cam["fx"]*p[1], cam["fy"]*p[2], p[0]-cam["d_cx"]])
        _need(np.isfinite(axis).all() and normal@axis < 0., "flipped_normal")
    dc, dr = np.asarray([base, revised])@np.r_[1., point]-cam["d_cx"]
    _need(min(dc, dr) > HALF_CODE and abs(dr-dc) <= MAX_BASIN, "nonlocal_peak")
    # Horizontal rectification gives ray_R.x = ray_L.x - (d_raw-d_cx)/fx.
    # Check both candidate right apertures, even at a near-baseline tangent.
    right_radius = abs(normal[0])*6.5/cam["fx"]+abs(normal[1])*5.5/cam["fy"]
    _need(max(incidence-normal[0]*d/cam["fx"] for d in (dc, dr)) < -right_radius,
          "grazing_right")
    fb = cam["fx"]*cam["baseline_mm"]
    return float(incidence*fb*(1./dr-1./dc)), float(dc), float(dr)


def _same_support(region, cells):
    """Do not relocate the sampling lattice after a metric change."""
    if not np.all(region.safe(cells.x, cells.y, 0)):
        return False
    i, t, j = np.nonzero(cells.valid)
    q = cells.q[i, t, j].astype(int)
    seed = (q+32)//64
    other = seed-((q % 64) == 32)
    return all(np.all(region.safe(cells.x[i]-k, cells.y[i], 1))
               for k in (np.minimum(seed, 95), np.maximum(other, 1)))


def _face(frames, state, points, region, vector, high, high_side, model, row):
    cam = region.cam
    cells, sites, rejects = z._collect(frames, region)
    row.update(sites=sites, cells=len(cells.x), exposures=int(cells.valid.sum()),
               mismatch=rejects["not_reproduced"], status="insufficient")
    if row["mismatch"]:
        row["status"] = "sensor_mismatch"
        raise _Conflict("sensor_mismatch")
    if len(cells.x) < 2*z.MIN_CELLS:
        return None
    stable = _stable(state, frames, cells)
    row.update(stable=int(stable.sum()))
    # Keep the exact optical model's population. A stable independent
    # native core is additionally required around the evaluation location.
    fits, _ = z._models(z._rows(cells, cam))
    if model not in fits or fits[model][1] != len(cells.x):
        return None
    folds = [_fold(cells, cam, model, t, parity)
             for t in (0, 1) for parity in (0, 1)]
    row["supported_folds"] = sum(p is not None for p in folds)
    if row["supported_folds"] != 4:
        row["status"] = "no_four_fold_support"
        return None
    xy = np.column_stack((cells.x, cells.y)).astype(float)
    order = (cells.x//z.NX+cells.y//z.NY) % 2
    if min(int((stable & (order == i)).sum()) for i in (0, 1)) < z.MIN_CELLS:
        return None
    center = xy[stable].mean(0)
    if not all(_inside(xy[stable & (order == i)], center) for i in (0, 1)):
        row["status"] = "extrapolation"
        return None
    point = center-[cam["cx"], cam["cy"]]
    selected = high if high_side else ~high
    outward = vector if high_side else -vector
    row["status"] = "conflict"
    full = (fits["center"][0], fits[model][0])
    delta, dc, dr = _difference(full, point, cam, outward)
    shifts = [_difference(pair, point, cam, outward)[0] for pair in folds]
    row.update(center_delta_px=dr-dc, normal_delta_mm=delta,
               min_fold_mm=min(shifts), max_fold_mm=max(shifts))
    if abs(dr-dc) <= HALF_CODE:
        row["status"] = "subcode"
        return None
    _need(all(d*delta > 0. for d in shifts), "fold_conflict")
    # A plane already corrected by the upstream pose may be nearer to the
    # physical response than to the point baseline. Never pay the bias twice.
    factor = cam["fx"]*cam["baseline_mm"]
    ray = np.array([point[0]/cam["fx"], point[1]/cam["fy"], 1.])
    distance = float(points[selected].mean(0)@outward)
    _need(distance < -abs(delta), "backface")
    numerator = float(factor*(ray@outward))
    before, after = numerator/distance, numerator/(distance+delta)
    _need(max(abs(before-dc), abs(before-dr)) < .78, "wrong_surface")
    _need(abs(after-dr) < abs(before-dr), "already_corrected")
    row["status"] = "supported"
    return _Move(region.name, outward, selected, delta, cells)


def _candidate(state, points, moves, sign):
    cam = state.chart.cam
    updated = points.copy()
    for m in moves:
        updated[m.selected] += m.normal*(sign*m.amount)
    # Dot products on the unmoved faces must remain invariant even if
    # another visible plane moved along a different axis simultaneously.
    for m in moves:
        _need(np.allclose((updated-points)@m.normal,
                          m.selected*(sign*m.amount), atol=1.e-6, rtol=0.), "opposite_plane")
    axes, before = lines.basis(points)
    revised_axes, after = lines.basis(updated)
    _need(np.allclose(revised_axes, axes, atol=1.e-6, rtol=0.)
          and np.max(abs(np.log(after/before))) <= np.log(1.08), "shape_change")
    _need(np.array_equal(lines.facing(updated, cam), lines.facing(points, cam)), "visibility")
    # The original bottom plane is fixed. A possibly relevelled prior has
    # a small inclination relative to the measured support. Its four contact
    # changes must each stay below the floor effect of half a native code.
    up = state.chart.n
    bottom = points[::2]
    change = abs((updated[::2]-bottom)@up)
    fb = cam["fx"]*cam["baseline_mm"]
    d = fb/bottom[:, 2]
    _need(d.min() > HALF_CODE and np.all(
        change <= abs(bottom@up)*HALF_CODE/(d-HALF_CODE)+1.e-8), "floor_motion")
    # Use the actual production reprojector. Do not reuse a stale seed
    # projection, its earlier checks, its review flag or any publication id.
    box = measure.geometry(after[[1, 2, 0]], updated, cam)
    box["method"] = state.proposal["method"]
    if state.zones is not None:
        state.zones.disjoint(box)
    max_shift = float(np.linalg.norm(lines.projection(updated, cam)
                                      -lines.projection(points, cam), axis=2).max())
    _need(max_shift <= MAX_SHIFT, "projected_shift")
    checked = z._regions(cam, None, updated)
    _need(all(m.key in checked and _same_support(checked[m.key], m.cells) for m in moves),
          "crossed_aperture")
    return box, dict(max_shift_px=max_shift, max_ground_change_mm=float(change.max()))


def propose(frames, state, *, mode="window"):
    """Return (candidate, numeric audit). Pass acquire.reviewed(..., 'refine').

    On no support, return the SAME original proposal. A rejected/no initial
    input yields no new box. A positive applied flag is a geometric change
    only. The caller must retain the complete original admission and issue
    new checks from the original eight exposures before even scoring it.
    """
    if mode not in MODES:
        raise ValueError("unknown_window_constraint_mode")
    base = getattr(state, "proposal", None)
    log = dict(schema="window-constraint-1", mode=mode, diagnostic_only=True,
               applied=False, faces={}, reason="no_reviewed_box")
    if not isinstance(base, dict) or "dims" not in base:
        return base, log
    try:
        points, cam = _checked_input(frames, state)
        regions = z._regions(cam, None, points)
        visible = lines.facing(points, cam)
        axes, _ = lines.basis(points)
        moves = []
        model = mode.removeprefix("reverse_")
        # Use one rule for each binocularly visible face. Visibility is a
        # camera/normal test. No axis name selects a different estimator.
        for j, bit in enumerate(lines.BITS):
            if not visible[:, j].any():
                continue
            key = "axis"+str(j)
            _need(key in regions and visible[:, j].sum() == 1, "inconsistent_visibility")
            item = log["faces"][key] = {}
            shift = _face(frames, state, points, regions[key], axes[j],
                          (np.arange(8) & bit) != 0, visible[1, j], model, item)
            if shift is not None:
                moves.append(shift)
        _need(moves, "no_supported_change")
        # Both counterfactual arms must fit the same aperture and local safety
        # envelope. Never shrink a displacement or choose a subset to succeed.
        forward, positive = _candidate(state, points, moves, 1.)
        reverse, negative = _candidate(state, points, moves, -1.)
        control = mode.startswith("reverse_")
        log.update(applied=True, reason="proposed", moved=len(moves),
                   direction=-1 if control else 1, forward=positive, reverse=negative)
        return (reverse if control else forward), log
    except _Conflict as exc:
        log["reason"] = exc.args[0]
    except measure.NUMERIC:
        log["reason"] = "geometry_veto"
    return base, log
