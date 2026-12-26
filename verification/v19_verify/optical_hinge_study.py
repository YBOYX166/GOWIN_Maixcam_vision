"""Research: binocular hinge reconstruction without narrow-wall depth in the fit.

Only the broad face supplies scale, via independent rectified Q6 cells. Its
measured transverse lines determine up, without a floor, size or pose prior.
Fold position follows from optical line intersections. Check the FREE turn of
the second face before considering any rectangular hypothesis. Require actual
endpoints in both eyes. No intersection of extended lines alone proves length.

A diagnostic is NOT an accepted model. The trace can contain single-view
conditional lengths and perturbation sensitivities even if solve() raises
ValueError. A returned hypothesis still has two occluded corners, unobserved
floor and unverified accuracy. Pixels cannot verify external baseline scale.

Use the same immutable eight-frame transport, exposure and camera validation
as corner_bundle_live. No file or device I/O. Never install in production.
"""
from dataclasses import dataclass, replace
from types import SimpleNamespace
from zlib import crc32

import numpy as np
import cv2
import base_hinge_study as base
import corner_bundle_study as cb
from geometry_v11 import burst, measure, panels
from geometry_v11.joint import lines
from geometry_v11.panels import need
from geometry_v11.quality import scoped_motion
from geometry_v11.v19 import flank
from geometry_v11.v19.work_cut import uninterrupted
from udp_contest_v9 import DTYPE


@dataclass(frozen=True)
class Line:
    n: np.ndarray
    b: float
    sigma: float
    mid: np.ndarray
    span: float

    def normal(self, cam, eye):
        return np.r_[self.n, -self.b] @ base._projector(cam, eye)

    def shift(self, factor, tilt=False):
        if tilt:
            phi = factor * 2.*self.sigma/self.span
            n = np.cos(phi)*self.n + np.sin(phi)*np.array([-self.n[1], self.n[0]])
            return replace(self, n=n, b=float(self.mid@n))
        return replace(self, b=self.b + factor*self.sigma)


@dataclass(frozen=True)
class Frame:
    hinge: np.ndarray            # two common endpoints, 3D
    axes: np.ndarray             # [up, along the broad panel, depth normal]
    lengths: np.ndarray          # H, first span, second span. NaN when absent.
    witnesses: dict              # tangential observations or verticals per span

    def state(self):
        need(np.isfinite(self.lengths).all() and (self.lengths > 0.).all(), "no_endpoints")
        return cb.State(self.hinge[0], self.axes, self.lengths)


@dataclass(frozen=True)
class Window:
    optical: dict
    primary: np.ndarray
    alternate: np.ndarray
    fitted: Frame
    sensitivity: np.ndarray
    issues: tuple


def _number(x):
    return round(float(x), 5) if np.isfinite(x) else None


def _values(a):
    return [_number(x) for x in a]


def _canonical(uv):
    """Only choose which plane to use, never read nominated dimensions."""
    cb._geometry(uv)
    span = np.linalg.norm(uv[:, [2, 4]]-uv[:, 0, None], axis=-1)
    order = np.argmax(span, axis=1)
    need(order[0] == order[1], "inconsistent_broad_panel")
    return uv[:, [0, 1, 4, 5, 2, 3]] if order[0] else uv


def _plane_split(ev, k, frag, cam, uv, info):
    """Two disjoint cell sets, first for the fit and second only to challenge."""
    q = ev.med[k]
    stable = ev.pairs[k] & (ev.pool[k] >= 3) & (abs(q.astype("i")-frag[-1]["disp_q"]) <= 16)
    cells = ((np.arange(480)[:, None]//8 + np.arange(640)[None]//8) % 2) == 0
    face = uv[0, list(cb.FACES[0])]
    # Exclude a full correlation footprint on the broad face as well.
    # In particular, a good-looking, stable code close to the common
    # edge may carry foreground leakage from the other side.
    inside = np.zeros(q.shape, "u1")
    cv2.fillConvexPoly(inside, np.rint(face).astype("i"), 1)
    stable &= cv2.erode(inside, np.ones((23, 23), "u1")).astype(bool)
    planes = tuple(cb._plane(face, q, stable & mask, cam, f"wide_{i}") for i, mask in enumerate((cells, ~cells)))
    errors = []
    for i, p in enumerate(planes):
        r = abs(p.disparity - p.rays@planes[1-i].coefficient)
        errors.append([np.median(r), np.percentile(r, 90)])
    info.update(training_tiles=[len(p.rays) for p in planes], held_q=[_values(x) for x in errors])
    need(max(e[0] for e in errors) < .25 and max(e[1] for e in errors) < .55, "wide_spatial_conflict")
    return planes


def _observe(frag, uv, info):
    eyes = tuple(np.mean([f[key] for f in frag], axis=0, dtype="f") for key in cb.CAMERAS)
    bright = flank.lightcurve(tuple(np.rint(img).astype("u1") for img in eyes))
    found = {}
    statuses = info["optical"] = {}
    for eye in (0, 1):
        for j, seg in enumerate(uv[eye, cb.EDGES]):
            name = "LR"[eye]+str(j)
            try:
                if j < 3:
                    n, b, sigma = cb._line(eyes[eye], seg, name)
                    statuses[name] = "raw"
                else:
                    audit = {}
                    edge = base._edge(eyes[eye], bright[eye], seg, name, audit)
                    n, b, sigma = edge.normal, edge.offset, edge.sigma
                    statuses[name] = "curve_checked" if audit["curve"] else "raw"
            except ValueError as exc:
                statuses[name] = str(exc)
                continue
            p = seg + (b - seg@n)[:, None]*n
            found[eye, j] = Line(n, b, sigma, p.mean(0), float(np.linalg.norm(p[1]-p[0])))
    need(all((eye, j) in found for eye in (0, 1) for j in (3, 4, 5)), "missing_bilateral_transverse")
    need(any((eye, 6) in found for eye in (0, 1)), "no_upper_turn")
    return eyes, found


def _axis(alpha, optical, cam, uv):
    """A measured line backprojects to a plane through its optical centre.

    The component of that plane's normal tangent to the broad face is up.
    Neither slope, roll nor the external distance to the floor is specified.
    """
    normal = alpha/np.linalg.norm(alpha)
    dist = cam["fx"]*cam["baseline_mm"]/np.linalg.norm(alpha)
    estimates = []
    for eye in (0, 1):
        for j in (3, 4):
            m = optical[eye, j].normal(cam, eye)
            u = m - (m@normal)*normal
            norm = np.linalg.norm(u)
            need(norm > cb.EPS and abs(u[1]) > cb.EPS, "no_up_direction")
            estimates.append(u*(-np.sign(u[1])/norm))
    up = np.mean(estimates, axis=0)
    need(np.linalg.norm(up) > cb.EPS, "opposed_up")
    up /= np.linalg.norm(up)
    tangent = np.cross(up, normal)
    # Only the handedness of the proposal is used here.
    ray = panels.rays(optical[0, 3].mid[None], cam)[0]
    dp = (tangent[:2]-ray[:2]*tangent[2])*[cam["fx"], cam["fy"]]
    if dp@(uv[0, 2]-uv[0, 0]) < 0.:
        tangent *= -1.
    spread = np.degrees(np.arccos(np.clip(np.min(np.asarray(estimates)@up), -1., 1.)))
    return np.stack([up, tangent, normal]), dist, spread


def _fold(axes, dist, optical, cam, audit=None):
    """Solve bottom/top coordinates and a single free fold abscissa.

    Every horizontal line is incident on one fold corner. Each observed
    vertical fold line is incident on both. Omitting an unavailable vertical
    removes its rows. It is never injected as a prediction from the seed.
    """
    up, tangent, normal = axes
    rows, values, weights, groups = [], [], [], []
    for (eye, j), edge in optical.items():
        if j not in (0, 3, 4, 5, 6):
            continue
        m = edge.normal(cam, eye)
        side = base._origin(cam, eye) - dist*normal
        for top in ((0, 1) if j == 0 else (int(j in (4, 6)),)):
            row = np.zeros(3)
            row[top], row[2] = m@up, m@tangent
            rows.append(row)
            values.append(m@side)
            weights.append(1./(edge.sigma*(np.sqrt(2.) if j == 0 else 1.)))
            groups.append(10*eye + j)
    A, y, w = map(np.asarray, (rows, values, weights))
    def solve(mask):
        p, _, rank, sv = np.linalg.lstsq(A[mask]*w[mask, None], y[mask]*w[mask], rcond=None)
        need(rank == 3 and sv[-1] > .002*sv[0] and p[1] > p[0], "unobservable_fold")
        foot = dist*normal+p[2]*tangent
        return foot+p[:2, None]*up, p
    H, xyz = solve(np.ones(len(A), bool))
    need((H[:, 2] > 0.).all(), "rear_fold")
    if audit is not None:
        errors = []
        for group in np.unique(groups):
            test = np.asarray(groups) == group
            V, p = solve(~test)
            dy = (A[test]@p - y[test])/V[:, 2].min()
            errors.extend(abs(dy))
        audit["hinge_loo_px"] = float(max(errors))
    return H


def _free_turn(optical, up, tangent, normal, cam):
    """Backproject each side line INTO its level plane, with no right angle.

    Propagate line-angle uncertainty about its own midpoint. This is a test
    of consistency, not an independent source of size or a probability.
    """
    turn, noise = [], []
    for (eye, j), e in optical.items():
        if j not in (5, 6):
            continue
        def yaw(edge):
            d = np.cross(up, edge.normal(cam, eye))
            if d@normal < 0.:
                d *= -1.
            need(d@normal > cb.EPS, "indeterminate_side_direction")
            return float(np.arctan2(d@tangent, d@normal))
        turn.append(yaw(e))
        tilt = abs(yaw(e.shift(.5, True))-yaw(e.shift(-.5, True)))/np.sqrt(2.)
        noise.append(max(tilt, 1.e-6))
    turn, noise = map(np.asarray, (turn, noise))
    weights = 1./noise**2
    angle = np.average(turn, weights=weights)
    sigma = np.hypot(1./np.sqrt(weights.sum()), np.sqrt(np.average((turn-angle)**2, weights=weights)))
    return float(np.degrees(angle)), float(np.degrees(sigma)), _values(np.degrees(turn))


def _corners(optical, H, cam, info):
    """Direct checks on the optical bend, without inventing a missing line."""
    uv = lines.projection(H, cam)
    observed, turn_sin, delta = {}, [], []
    for eye in (0, 1):
        for top in (0, 1):
            if (eye, 5+top) not in optical:
                continue
            first, second = (optical[eye, i+top] for i in (3, 5))
            matrix = np.stack([first.n, second.n])
            sin = abs(np.linalg.det(matrix))
            turn_sin.append(sin)
            if sin <= .30:
                continue
            at = np.linalg.solve(matrix, [first.b, second.b])
            observed[eye, top] = at
            delta.append(np.linalg.norm(uv[eye, top]-at))
    info["turn_sin"] = _values(turn_sin)
    info["closure_px"] = _number(max(delta, default=np.inf))
    if not all((eye, 0) in observed for eye in (0, 1)):
        return ["unresolved_optical_turn"]
    gap = observed[0, 0] - observed[1, 0]
    info.update(base_epipolar_px=float(abs(gap[1])),
                base_d_error_px=float(abs(gap[0]-(uv[0, 0, 0]-uv[1, 0, 0]))))
    checks = [(max(delta) < 1.50, "optical_fold_conflict"),
              (abs(gap[1]) < 1.20, "fold_epipolar"),
              (info["base_d_error_px"] < 1.25, "fold_disparity")]
    return [reason for ok, reason in checks if not ok]


def _stops(eyes, optical, up, uv, cam, info):
    """Only a uniquely isolated terminal step can add an endpoint constraint."""
    decisions = info["stops"] = {}
    ends = {}
    for (eye, j), line in optical.items():
        if j < 3:
            continue
        name = "LR"[eye]+str(j)
        edge = uv[eye, cb.EDGES[j]]
        segment = edge + (line.b - edge@line.n)[:, None]*line.n
        t = (segment[1]-segment[0])/line.span
        sensor = base.Edge(line.n, line.b, line.sigma, t, segment[1], line.span)
        try:
            stop = base._termination(eyes[eye], sensor, up, cam, eye, name, {})
        except ValueError as exc:
            decisions[name] = str(exc)
            continue
        decisions[name] = "unique"
        ends[eye, j+4] = Line(t, float(t@stop.point), stop.sigma, stop.point, 1.)
    return ends


def _spans(axes, H, optical, cam):
    """Lengths are *only* solved from a real terminal tangent or outer vertical.

    A transverse line alone constrains direction and contact, not where it
    ends. Conditioning is in physical distance per image pixel. Report
    possible single-view estimates separately; no eye substitution.
    """
    lengths = [np.linalg.norm(H[1]-H[0])]
    proof = {}
    for side in (0, 1):
        direction = axes[side+1]
        rows, weights, values, labels = [], [], [], []
        for (eye, j), edge in optical.items():
            if j not in (side+1, 7+side*2, 8+side*2):
                continue
            m = edge.normal(cam, eye)
            a = m@direction
            if abs(a) <= cb.EPS:
                continue
            for top in ((0, 1) if j < 3 else (int(j%2 == 0),)):
                b = m@(base._origin(cam, eye)-H[top])
                rows.append(a)
                weights.append(1./(edge.sigma*(np.sqrt(2.) if j < 3 else 1.)))
                values.append(b)
                labels.append((eye, j, top))
        a, w, b = map(np.asarray, (rows, weights, values))
        denom = np.sum((a*w)**2)
        length = np.sum(a*b*w*w)/denom if denom > cb.EPS else np.nan
        lengths.append(length)
        proof[side] = (a, b, w, labels)
    return Frame(H, axes, np.array(lengths), proof)


def _observability(frame, optical, cam, info):
    issues, errors = [], []
    def add(ok, why):
        if not ok:
            issues.append(why)
    H = frame.hinge
    for (eye, j), line in optical.items():
        if j == 0 or 3 <= j <= 6:
            targets = H if j == 0 else H[[int(j%2 == 0)]]
            error = panels.project(targets, cam, eye)@line.n-line.b
            errors.extend(abs(error))
    for side, label in enumerate(("broad", "narrow")):
        a, b, w, tags = frame.witnesses[side]
        length = frame.lengths[side+1]
        supported = [any(i == eye and top == 0 for i, j, top in tags) for eye in (0, 1)]
        evidence = info[label] = {"base_eyes": supported}
        add(all(supported), "missing_" + label + "_endpoint")
        if not np.isfinite(length) or length <= 0.:
            add(False, "no_positive_" + label)
            continue
        end = H + length*frame.axes[1+side]
        add(end[:, 2].min() > 0., "behind_" + label)
        eye_lengths = []
        for eye in (0, 1):
            group = np.asarray([i == eye for i, _, _ in tags], bool)
            denom = np.sum((a[group]*w[group])**2)
            value = np.sum((a*b*w*w)[group])/denom if denom > cb.EPS else np.nan
            eye_lengths.append(value)
        evidence["individual_mm"] = _values(eye_lengths)
        evidence["mm_per_px"] = _values(np.array([end[top, 2] for _, _, top in tags])/abs(a))
        for (eye, j), row in optical.items():
            if j == side+1:
                test = end
            elif j in (3+2*side, 4+2*side, 7+2*side, 8+2*side):
                test = end[[int(j%2 == 0)]]
            else:
                continue
            err = panels.project(test, cam, eye)@row.n - row.b
            errors.extend(abs(err))
        if all(supported) and np.isfinite(eye_lengths).all():
            diff = abs(eye_lengths[0]-eye_lengths[1])/length
            evidence["eye_gap"] = _number(diff)
            add(diff < cb.MAX_RELATIVE, "binocular_" + label + "_disagreement")
    info.update(projection_max_px=float(max(errors)), projection_rms_px=float(np.sqrt(np.mean(np.square(errors)))))
    add(info["projection_max_px"] < 1.5 and info["projection_rms_px"] < .75, "corner_reprojection")
    return issues


def _reconstruct(alpha, optical, cam, uv, audit=None):
    axes, dist, _ = _axis(alpha, optical, cam, uv)
    H = _fold(axes, dist, optical, cam, audit)
    return _spans(axes, H, optical, cam)


def _budget(frame, primary, alternate, optical, cam, uv, info):
    """First-order-sized, finite perturbations; never divide by frame count.

    A line offset is shared by its endpoints, by both time windows and
    possibly both cameras. Vary each eye separately, then sum absolute
    effects of a paired edge. Separate shifts and tilts. Disturb the broad
    plane independently, including spatial counter-fit and common Q6 bias.
    No narrow-plane disparity enters this calculation.
    """
    def difference(a, lineset, camera):
        try:
            trial = _reconstruct(a, lineset, camera, uv)
        except measure.NUMERIC:
            return np.full(3, np.inf)
        delta = abs(trial.lengths-frame.lengths)
        return np.where(np.isfinite(delta) & (trial.lengths > 0.), delta, np.inf)
    by_edge = np.zeros((2, 11, 3))
    for key, edge in optical.items():
        for tilt in ((False, True) if key[1] <= 6 else (False,)):
            variants = [difference(primary, {**optical, key: edge.shift(s, tilt)}, cam) for s in (-1., 1.)]
            by_edge[key] = np.maximum(by_edge[key], np.maximum(*variants))
    grouped = by_edge.sum(axis=0)
    # A shift in the hinge and in the opposite termination can co-occur.
    # A single shared disturbance of a wide transverse is counted only once.
    front = grouped[[0, 3, 4, 5, 6]].max(axis=0)
    broad = grouped[[1, 7, 8]].max(axis=0)
    narrow = grouped[[2, 9, 10]].max(axis=0)
    edge = front + np.maximum(broad, narrow)
    spatial = difference(alternate, optical, cam)
    scenarios = []
    for s in (1., -1.):
        scenarios.append(difference(primary + [0., 0., s*cb.DATUM_PX], optical, cam))
        shifted = dict(cam, d_cx=cam["d_cx"]+s*cb.SHIFT_PX)
        scenarios.append(difference(primary, optical, shifted))
        scenarios.append(difference(primary - [0., 0., s*cb.SHIFT_PX], optical, shifted))
    calibrated = np.max(scenarios, axis=0)
    absolute = edge + np.maximum(spatial, calibrated)
    relative = np.full(3, np.inf)
    np.divide(absolute, frame.lengths, out=relative, where=frame.lengths > 0.)
    info.update(order=["height", "broad", "narrow"], outline_mm=_values(edge),
                spatial_mm=_values(spatial), instrument_mm=_values(calibrated), stress=_values(relative))
    return relative


def _window(ev, frames, cam, uv, k, info, *, vertices=False, background=False):
    frag = frames[4*(k-1):4*k]
    primary, alternate = _plane_split(ev, k, frag, cam, uv, info)
    eyes, optical = _observe(frag, uv, info)
    if background:
        # Uncover a missing vertical edge only when an independent transition
        # in the exterior stereo texture supports it. Neither fitted corners
        # nor previously measured lines may be replaced.
        from background_strip_study import supplement
        additions = supplement(ev, cam, frames, uv, k, info.setdefault("exterior", {}))
        need(optical.keys().isdisjoint(additions), "replaced_optical_witness")
        optical.update(additions)
    a, b = primary.coefficient, alternate.coefficient
    axes, dist, spread = _axis(a, optical, cam, uv)
    info["up_spread_deg"] = float(spread)
    H = _fold(axes, dist, optical, cam, info)
    issues = _corners(optical, H, cam, info)
    if info["hinge_loo_px"] >= 1.25:
        issues.append("fold_reprojection")
    theta, sigma, independent = _free_turn(optical, *axes, cam)
    info.update(free_angle_deg=90.+theta, angular_noise_deg=sigma, offsets_deg=independent)
    if abs(theta)+2.*sigma >= 12.:
        issues.append("unresolved_free_turn")
    optical.update(_stops(eyes, optical, axes[0], uv, cam, info))
    if vertices:
        # Independent ablation. Never replace an existing observation, or
        # waive even one fold, hold-out or calibration perturbation veto.
        from vertex_end_study import supplement
        extras = supplement(ev, cam, frames, uv, k, axes, H, optical, info.setdefault("vertices", {}))
        need(optical.keys().isdisjoint(extras), "replaced_optical_witness")
        optical.update(extras)
    frame = _spans(axes, H, optical, cam)
    issues += _observability(frame, optical, cam, info)
    # Diagnostic candidate, never a reported measurement. Even an
    # unsupported monocular estimate may be useful for the error budget.
    info["conditional_hbt_mm"] = _values(frame.lengths)
    sensitivity = _budget(frame, a, b, optical, cam, uv, info)
    if sensitivity.max() > cb.MAX_RELATIVE:
        issues.append("insufficient_metric_resolution")
    info["issues"] = issues
    return Window(optical, a, b, frame, sensitivity, tuple(issues))


def _merge(wins, uv, cam, trace):
    frames = [w.fitted for w in wins]
    lengths = np.stack([s.lengths for s in frames])
    discrepancy = np.full(3, np.inf)
    np.divide(abs(lengths[0]-lengths[1]), lengths.min(0), out=discrepancy, where=lengths.min(0)>0.)
    trace["discrepancy"] = _values(discrepancy)
    stress = np.maximum(wins[0].sensitivity, wins[1].sensitivity)
    trace["sensitivity"] = dict(order=["height", "broad", "narrow"], stress=_values(stress))
    # Both independent half-bursts must pass on their own. A missing
    # constraint is not repaired with an endpoint from the other half.
    for w in wins:
        if w.issues:
            raise ValueError(w.issues[0])
    need(discrepancy.max() < .015, "surface_changed")
    predictions = []
    for i in (0, 1):
        t = trace[f"held_{2-i}"] = {}
        issues = _observability(frames[i], wins[1-i].optical, cam, t)
        need(not issues, "cross_window_conflict")
        predictions.append(lines.projection(frames[i].state().vertices()[:6], cam))
    trace["drift_px"] = float(np.linalg.norm(predictions[0]-predictions[1], axis=-1).max())
    need(trace["drift_px"] < 1., "moving_endpoints")
    # Equal-weight mean of compatible independent local frames with an
    # orthogonal Procrustes projection. Never select the best-looking half.
    U, _, V = np.linalg.svd(frames[0].axes+frames[1].axes)
    axes = U@V
    O = .5*(frames[0].hinge[0]+frames[1].hinge[0])
    state = cb.State(O, axes, lengths.mean(0))
    v = state.vertices()
    level = (np.stack([base._origin(cam, i) for i in (0, 1)])-O)@axes[0]
    need(lines.facing(v, cam)[0, 1:].all() and (level>0.).all() and (level<state.sizes[0]).all(),
         "unexpected_visibility")
    trace["joint_span_px"] = cb._geometry(lines.projection(v[:6], cam))
    for i, w in enumerate(wins, start=1):
        t = trace[f"joint_{i}"] = {}
        issues = _observability(Frame(v[:2], axes, state.sizes, w.fitted.witnesses), w.optical, cam, t)
        need(not issues, "joint_conflict")
    return state


def _fit(ev, frames, cam, uv0, trace, checkpoint=uninterrupted, *, vertices=False,
         background=False):
    uv = _canonical(uv0)
    trace["seed_span_px"] = cb._geometry(uv)
    wins, errors = [], []
    for k in (1, 2):
        checkpoint(f"optical_half_{k}")
        info = trace[f"half_{k}"] = {}
        try:
            wins.append(_window(ev, frames, cam, uv, k, info, vertices=vertices,
                                background=background))
        except measure.NUMERIC as exc:
            info["failure"] = str(exc)
            errors.append(exc)
    if errors:
        raise errors[0]
    return _merge(wins, uv, cam, trace)


def solve(ev, cam, frames, *, trace=None, rays=None, checkpoint=uninterrupted, vertices=False,
          background=False):
    """Conditional study only. See module contract. Abstain on measure.NUMERIC."""
    trace = {} if trace is None else trace
    need(not trace, "nonempty_trace")
    need(len(frames) == 8 and all(v.dtype == DTYPE and not v.flags.writeable
         and v.flags.c_contiguous and v.shape == (480, 640) for v in frames), "read_only_burst")
    need(all(f.ctypes.data == t.ctypes.data for f, t in
             zip(ev.items, (frames[7], frames[3], frames[7]), strict=True)), "unrelated_evidence")
    for name in ("raw_left", "raw_right"):
        need(len({crc32(f[name].tobytes()) for f in frames}) == 8, "replayed_eye")
    trace["motion"] = float(burst.check([(f["raw_left"].copy(), f["raw_right"].copy()) for f in frames]))
    zones = None
    if trace["motion"] > 1.:
        need(rays is not None, "moved_surface")
        zones = scoped_motion.inspect(frames, rays)
        ev = zones.evidence(frames)
    checkpoint("optical_nomination")
    seed = trace["seed"] = {}
    _, box, _ = flank.solve(ev, cam, frames, zones=zones, trace=seed, checkpoint=checkpoint)
    uv0 = lines.projection(np.asarray(box["corners"][:6]), cam)
    need(not (vertices and background), "independent_trials_only")
    state = _fit(ev, frames, cam, uv0, trace, checkpoint, vertices=vertices,
                 background=background)
    # Retain original witnesses after the candidate moves. Narrow-wall Q6
    # is used by the original nomination and as a final independent veto,
    # never as a metric equation for the new thickness or its Jacobian.
    checkpoint("optical_review")
    v = state.vertices()
    uv = lines.projection(v, cam)
    half = ev.pairs[1] & ev.pairs[2] & ev.observed[1]
    for i, ids in enumerate(cb.FACES):
        # Challenge the proposed extension against actual exterior Q6.
        # The narrow model is a prediction for this veto, not a fitted
        # narrow-plane observation or a source of metric evidence.
        n = state.axes[2-i]
        predicted = cam["fx"]*cam["baseline_mm"]*n/(state.origin@n)
        cb._outside(uv[0, list(ids)], SimpleNamespace(coefficient=predicted),
                    ev.med[0], half, cam, str(i))
    checked = cb._review(state, ev, cam, frames, zones, trace)
    checked.pop("observed_corners_mm")
    checked.update(method="optical_hinge_research", measured_base_ends_mm=v[[2, 4]].tolist(),
                   solved_hinge_mm=v[:2].tolist(), conditional_top_ends_mm=v[[3, 5]].tolist())
    if vertices:
        checked["method"] = "optical_end_research"
    if background:
        checked["method"] = "optical_exterior_research"
    return checked
