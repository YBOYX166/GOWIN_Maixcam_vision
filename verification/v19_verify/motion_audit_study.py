"""Purely observational motion audit for a verified single-threaded Probe.

    with observe(probe, rows[7], row, counts, previous=rows[7+index]):
        face = probe.challenge(measure.planes(row), row)

The caller already verifies a continuous burst with acquire.verified and the
original camera, synchronization and transport gates. This tool is a second
check on attribution. It never calls the challenge, changes a mask, chooses
a different exposure, permits a vetoed target, or measures real-time speed.
Run outside any probe_failure_study.diagnostics context, as the outer scope.
Only integer totals with a fixed vocabulary leave this module. No logs or I/O.

Each result is conditional on the real challenge disposition. "ok" is a
challenge success, not a published model. "seed.first" assigns one earliest
overlap per audited challenge. Later conditions can co-occur. Geometric
overlap is an exposure to risk, not proof of object motion. Background
regressions are counterfactuals, not camera register readings. Neither they
nor stable Q6 can exonerate an occluder. Reject any audit containing
audit.invalid.*, audit.errors or *.disagreement rather than silently shrinking
the denominator.
"""
from collections import Counter
from contextlib import contextmanager
import zlib

import cv2
import numpy as np
from udp_contest_v9 import DTYPE

SHAPE = (480, 640)
EYES = ("left", "right")
SAMPLES = np.s_[3:-2:2, 3:-2:2]
OUTCOME = {"motion_at_object": "motion", "lost_second_surface": "lost",
           "global_lighting_change": "global", "broad_motion": "broad"}
K6 = np.ones((6, 6), "u1")
K9 = np.ones((9, 9), "u1")
K11 = np.ones((11, 11), "u1")
K13 = np.ones((11, 13), "u1")
K96 = np.ones((1, 96), "u1")
K29 = np.ones((29, 29), "u1")
K57 = np.ones((57, 57), "u1")
K23 = np.ones((23, 23), "u1")


class _Invalid(Exception):
    pass


def _check(condition, reason):
    if not condition:
        raise _Invalid(reason)


def _n(a):
    return int(np.count_nonzero(a))


def _m(x):
    return int(round(1000.*float(x)))


def _words(frame):
    raw = frame["raw"]
    _check(type(raw) is bytes and len(raw) == 480*640*7, "raw")
    _check(zlib.crc32(raw) == frame["crc32"], "crc")
    pixels = np.frombuffer(raw, DTYPE).reshape(SHAPE)
    _check(all(np.array_equal(pixels[k], frame[k]) for k in DTYPE.names), "planes")
    keys = tuple(zlib.crc32(raw[i::7]) for i in (0, 1))
    return pixels, keys


def _gap(a, b):
    _check(all(a[k] == b[k] for k in ("cfg_epoch", "calib_id", "generation"))
           and a.get("rx_epoch") == b.get("rx_epoch"), "epoch")
    return (int(b["frame_id"])-int(a["frame_id"])) & 0xffffffff


def _bound(probe, anchor, frame, previous):
    _check(probe.guard is not None, "guard")
    _check(0 < _gap(anchor, frame) < 2**31, "order")
    first, first_keys = _words(anchor)
    now, now_keys = _words(frame)
    roster = probe.eye_keys
    _check(len(roster) == 8 and roster[-1] == first_keys and
           all(len(set(k)) == 8 for k in zip(*roster, strict=True)), "anchor")
    _check(frame["crc32"] != anchor["crc32"] and
           all(key not in keys for key, keys in zip(now_keys, zip(*roster), strict=True)),
           "repeated")
    prior = None
    if previous is not None:
        _check(_gap(previous, frame) == 1, "previous")
        if _gap(anchor, previous) == 0:
            _check(previous["raw"] == anchor["raw"] and
                   previous["crc32"] == anchor["crc32"], "previous")
            prior = first
        else:
            prior, keys = _words(previous)
            _check(previous["crc32"] != frame["crc32"] and
                   all(a != b for a, b in zip(now_keys, keys, strict=True)), "repeated")
    return first, now, prior


def _field(a, b):
    """Exactly Guard's signed 6x6 arithmetic, including float32 reductions."""
    delta = cv2.subtract(a, b, dtype=cv2.CV_16S)
    values = cv2.boxFilter(delta, cv2.CV_32F, (6, 6), normalize=True)[SAMPLES]
    sparse = values[::3, ::3]
    center = float(np.median(sparse))
    sigma = 1.4826*float(np.median(abs(sparse-center)))
    cutoff = 9.*max(1., sigma)
    ratio = abs(values.astype("f8")-center)/cutoff
    return values, center, sigma, cutoff, ratio


def _hot(guard, eye, first, now, prior, global_exit, out):
    name = "raw_"+EYES[eye]
    a, b = np.ascontiguousarray(first[name]), np.ascontiguousarray(now[name])
    field = _field(a, b)
    values, center, sigma, cutoff, ratio = field
    hot = ratio > 1.
    full = np.zeros(SHAPE, "u1")
    full[SAMPLES] = hot
    if guard.packed is None:
        _check(np.array_equal(a, guard.original[eye]), "guard_anchor")
    else:
        packed = guard.packed
        sums = cv2.boxFilter(a, cv2.CV_32F, (6, 6), normalize=False)[SAMPLES]
        _check(np.array_equal(sums, (packed.baseline >> (16*eye)) & 65535), "guard_anchor")
        if not np.array_equal(packed.work[eye], values):
            out["packed_values.disagreement"] += 1
        # The left global veto can short-circuit BOTH threshold masks.
        if not global_exit and not np.array_equal(packed.masks[eye], full):
            out["packed_mask.disagreement"] += 1
    out["exposures"] += 1
    out["center_milli_dn_sum"] += _m(center)
    out["abs_center_milli_dn_sum"] += _m(abs(center))
    out["sigma_milli_dn_sum"] += _m(sigma)
    out["cutoff_milli_dn_sum"] += _m(cutoff)
    out["peak_milli_ratio_sum"] += _m(ratio.max())
    out["global_veto"] += int(abs(center) > 4.)
    out["samples"] += ratio.size
    out["near_below"] += _n((ratio >= .9) & (ratio < 1.))
    out["equal"] += _n(ratio == 1.)
    out["just_over"] += _n(hot & (ratio <= 1.1))
    out["hot"] += _n(hot)
    out["brightened_hot"] += _n(hot & (values < center))
    out["exposures_with_hot"] += int(hot.any())
    prev = None
    if prior is not None:
        _, offset, _, _, r = _field(np.ascontiguousarray(prior[name]), b)
        out["adjacent_exposures"] += 1
        out["adjacent_global"] += int(abs(offset) > 4.)
        if abs(offset) <= 4.:
            prev = r > 1.
            out["adjacent_hot"] += _n(prev)
            out["anchor_hot_adjacent_cold"] += _n(hot & ~prev)
    return a, field, full, prev


def _body(roi):
    a = np.zeros(SHAPE, "u1")
    rect, hull = roi
    a[rect] = hull
    return a


def _optical(rays, eye, body, six):
    """Nonzero Q4 weights, in both directions. Guard still uses ALL taps.

    Return the exact raw support of the projected seed and the rectified
    footprint of all thresholded raw windows. No intensity is interpolated.
    """
    word = rays.words[..., eye]
    ok = rays.usable[..., eye]
    idx = rays.index[..., eye]
    _check(np.array_equal(ok, word != 0xffffffff) and
           np.array_equal(idx[ok], word[ok] >> 8) and
           int(idx.max()) < body.size-641 and int(idx.min()) >= 0, "rays")
    uses = (body != 0) & ok
    active = np.zeros(body.size, "u1")
    footprint = np.zeros(SHAPE, "u1")
    x, y = (word & 15) != 0, (word & 240) != 0
    for step, weight in ((0, True), (1, x), (640, y), (641, x & y)):
        active[idx[uses & weight]+step] = 1
        if six is not None:
            footprint |= six.ravel()[idx+step] & ok & weight
    return active.reshape(SHAPE), footprint


def _intersect(a, b):
    return _n(a & b) != 0


def _scope(guard, eye, full, body, out):
    """Use the same anchor conventions as boxFilter, dilate and Guard."""
    changed = bool(full.any())
    zero = np.zeros(SHAPE, "u1")
    # A 6x6 box centered at i covers i-3 .. i+2, including the even anchor.
    six = cv2.dilate(full, K6, anchor=(2, 2)) if changed else None
    raw_body, weighted = _optical(guard.address.rays, eye, body, six)
    touch = cv2.dilate(raw_body, K6, anchor=(3, 3))[SAMPLES].astype(bool)
    if bool((touch & full[SAMPLES]).any()) != _intersect(weighted, body):
        out["inverse.disagreement"] += 1
    all_taps, halo = zero, zero
    if changed:
        all_taps = guard.address.project(six, eye)
        halo = guard.address.project(cv2.dilate(full, K9), eye)
        if (np.any(weighted > all_taps) or np.any(all_taps > halo) or
                not np.array_equal(halo, guard.address.rays.project(cv2.dilate(full, K9), eye))):
            out["projection.disagreement"] += 1
    out["positive_weight_pixels"] += _n(weighted)
    out["all_tap_pixels"] += _n(all_taps)
    out["halo_pixels"] += _n(halo)
    out["positive_body_pixels"] += _n(body & weighted)
    out["positive_inner_pixels"] += _n(cv2.erode(body, K11) & weighted)
    out["body_windows"] += _n(touch)
    out["body_hot"] += _n(touch & full[SAMPLES])
    return raw_body, touch, (weighted, all_taps, halo)


def _background(a, field, prev, raw_body, touch, out):
    """Test specific hypotheses using information outside the object only.

    Hold out every target window plus an 11-pixel raw apron. An overlapping
    sample reaches up to five raw pixels beyond the silhouette, plus one for
    central differences. A background regressor reaches at most four more.
    Training and control background samples are staggered by 8 in both axes.
    These models cannot establish whether sensor gain or scene light changed.
    """
    values, center, _, cutoff, ratio = field
    hot = touch & (ratio > 1.)
    out["body_near_below"] += _n(touch & (ratio >= .9) & (ratio < 1.))
    out["body_equal"] += _n(touch & (ratio == 1.))
    out["body_just_over"] += _n(hot & (ratio <= 1.1))
    if prev is not None:
        out["body_predecessor_tests"] += _n(hot)
        out["body_anchor_hot_adjacent_cold"] += _n(hot & ~prev)
    if not hot.any():
        return
    inner = cv2.erode(raw_body, K6, anchor=(3, 3), borderValue=0)[SAMPLES]
    out["body_inner_hot"] += _n(inner & hot)
    out["body_border_hot"] += _n((inner == 0) & hot)
    outer = cv2.dilate(raw_body, K23)[SAMPLES] == 0
    outer[[0, -1]] = False
    outer[:, [0, -1]] = False
    for y in np.flatnonzero(hot.any(axis=1)):
        ref = values[y, ::3][outer[y, ::3]]
        if len(ref) >= 8:
            # Per-row additive fluctuation. No sample of this target is used.
            delta = values[y, hot[y]].astype(float)-float(np.median(ref))
            out["row_tested"] += len(delta)
            out["row_below"] += _n(abs(delta) <= cutoff)
    luma = cv2.boxFilter(a, cv2.CV_32F, (6, 6), normalize=True)
    gx = (luma[3:-2:2, 4:-1:2]-luma[3:-2:2, 2:-3:2])*.5
    gy = (luma[4:-1:2, 3:-2:2]-luma[2:-3:2, 3:-2:2])*.5
    lum = luma[SAMPLES]
    interior = hot.copy()
    interior[[0, -1]] = False
    interior[:, [0, -1]] = False
    magnitude = np.hypot(gx[interior], gy[interior])
    err = abs(values[interior].astype(float)-center)
    out["edge_tested"] += len(err)
    # Necessary first-order magnitude only. No claim of actual movement.
    out["edge_one_px_can_span"] += _n(magnitude >= err)
    train = np.zeros_like(outer)
    hold = np.zeros_like(outer)
    train[::8, ::8] = True
    hold[4::8, 4::8] = True
    train &= outer
    hold &= outer
    if _n(train) < 8 or _n(hold) < 8:
        out["insufficient_background"] += 1
        return
    lo, hi = lum[train].min(), lum[train].max()
    target = interior & (lum >= lo) & (lum <= hi)

    def features(where):
        brightness = lum[where].astype(float)
        return np.column_stack((np.ones(len(brightness)), brightness-128., gx[where], gy[where]))

    design, valid, target_x = features(train), features(hold), features(target)
    y = values[train].astype(float)
    for mode, cols in (("tone.", 2), ("tone_shift.", 4)):
        coeff, _, rank, _ = np.linalg.lstsq(design[:, :cols], y, rcond=None)
        if rank != cols or not np.isfinite(coeff).all():
            out[mode+"unresolved"] += 1
            continue
        if cols == 4:
            size = float(np.linalg.norm(coeff[2:]))
            if size > 1.:
                out[mode+"not_micro"] += 1
                continue
            out[mode+"milli_px_sum"] += _m(size)
        out[mode+"fitted"] += 1
        out[mode+"abs_gain_change_ppm_sum"] += int(round(abs(coeff[1])*1.e6))
        test = values[hold].astype(float)
        before = abs(test-center)
        after = abs(test-valid[:, :cols]@coeff)
        out[mode+"control_samples"] += len(test)
        out[mode+"control_base_milli_dn_sum"] += _m(before.sum())
        out[mode+"control_after_milli_dn_sum"] += _m(after.sum())
        residual = values[target].astype(float)-target_x[:, :cols]@coeff
        out[mode+"tested"] += len(residual)
        out[mode+"below"] += _n(abs(residual) <= cutoff)
        if after.sum() < before.sum():
            out[mode+"improved_control"] += 1
            out[mode+"below_and_improved"] += _n(abs(residual) <= cutoff)


def _seed(support, bodies, out):
    """Isolate the actual source eye, separately from the tested silhouette."""
    order = ("same_eye6", "cross_eye6", "zero_weight6", "halo9",
             "span96", "window29", "outline57", "clear")
    first = []
    left, right = (s[2] for s in support)
    blocked = cv2.dilate(right, K96, anchor=(95, 0))
    protected = cv2.dilate(left | blocked, K29)
    projected = _n(left | right)
    area = _n(protected)
    out["seed.projected_pixels"] += projected
    out["seed.protected_pixels"] += area
    for i, (positive, all_taps, halo) in enumerate(support):
        span = blocked if i else left
        window = cv2.dilate(span, K29)
        final = cv2.dilate(window, K57)
        stages = (_intersect(positive, bodies[i]), _intersect(positive, bodies[1-i]),
                  *(_intersect(stage, bodies[0]) or _intersect(stage, bodies[1])
                    for stage in (all_taps, halo, span, window, final)), True)
        index = stages.index(True)
        first.append(index)
        prefix = "seed."+EYES[i]+"."
        out[prefix+"first."+order[index]] += 1
        for j, body in enumerate(bodies):
            out[prefix+"overlap_"+EYES[j]] += int(_intersect(final, body))
    first_hit = order[min(first)]
    out["seed.first."+first_hit] += 1
    out["seed.both_sources"] += int(max(first) < len(order)-1)
    return first_hit, projected, area


def _strong(f):
    q = f["disp_q"]
    return (q > 0) & (q < 6144) & ((f["conf"] & 0xd2) == 0xc2)


def _native(first, now, bodies, weighted, centers, out):
    """Use left-domain native codes to locate right support, never x=x.

    An integer nearest ray approximates the Q6 correspondence. Count exact
    half-integer ties separately. The right 13x11 union includes either seed.
    """
    body = bodies[0].astype(bool)
    a, b = body & _strong(first), body & _strong(now)
    drift = now["disp_q"].astype("i4")-first["disp_q"]
    common = a & b
    out["native.anchor"] += _n(a)
    out["native.current"] += _n(b)
    out["native.lost"] += _n(a & ~b)
    out["native.new"] += _n(~a & b)
    out["native.shared"] += _n(common)
    out["native.shared_abs_q6_sum"] += int(abs(drift[common]).sum())
    out["native.nearer_1px"] += _n(common & (drift > 64))
    out["native.farther_1px"] += _n(common & (drift < -64))
    left, right = weighted
    lwin = cv2.dilate(left, K11)
    rwin = cv2.dilate(right, K13)
    for key, f, valid in (("anchor", first, a), ("current", now, b)):
        pre = "native."+key+"."
        y, x = np.nonzero(valid)
        q = f["disp_q"][y, x].astype("i4")
        # Limit the candidate at the two D96 endpoints. Never index beyond
        # the physical right image, even when a source is truncated.
        x2 = x-np.clip((q+32)//64, 1, 95)
        ties = ((q & 63) == 32) & (q > 32) & (q < 6112)
        right_ok = (x2 >= 0) & (x2+ties < SHAPE[1])
        y, x, x2, ties = (t[right_ok] for t in (y, x, x2, ties))
        in_view = bodies[1][y, x2].astype(bool)
        out[pre+"rays"] += len(x)
        out[pre+"ties"] += _n(ties)
        out[pre+"both_bodies"] += _n(in_view)
        out[pre+"right_window_hot"] += _n(rwin[y, x2] | rwin[y, x2+ties])
        out[pre+"left_window_hot"] += _n(lwin[y, x])
        hl = left[y, x].astype(bool) & in_view & ~ties
        hr = right[y, x2].astype(bool) & in_view & ~ties
        both = hl & hr
        direct = hl | hr
        out[pre+"left_only"] += _n(hl & ~hr)
        out[pre+"right_only"] += _n(hr & ~hl)
        out[pre+"both"] += _n(both)
        out[pre+"direct_missing_pair_q"] += _n(direct & ~common[y, x])
        seen = direct & common[y, x]
        out[pre+"direct_paired"] += _n(seen)
        out[pre+"direct_over_1px"] += _n(seen & (abs(drift[y, x]) > 64))
        out[pre+"direct_nearer_1px"] += _n(seen & (drift[y, x] > 64))
        if both.any():
            yl, xl, xr = y[both], x[both], x2[both]
            dl = first["left"][yl, xl].astype(float)-now["left"][yl, xl]-centers[0]
            dr = first["right"][yl, xr].astype(float)-now["right"][yl, xr]-centers[1]
            out[pre+"same_direction"] += _n(dl*dr > 0.)
            out[pre+"opposite_direction"] += _n(dl*dr < 0.)


def _patches(patch, now, out):
    """Audit the seed addresses only. A translated fit may use other rays."""
    if patch is None:
        out["patch.unavailable"] += 1
        return
    code = now["disp_q"][patch.y, patch.x].astype(float)/64.
    strong = _strong(now)[patch.y, patch.x]
    residual = patch.seed-code
    ok = strong & (abs(residual) < .78)
    passed = 0
    for axis, ids, groups in zip(patch.supported, patch.by_face, patch.regions, strict=True):
        key = ("patch.axis0.", "patch.axis1.", "patch.axis2.")[int(axis)]
        accepted = ids[ok[ids]]
        n = len(accepted)
        ns = _n(strong[ids])
        out[key+"samples"] += len(ids)
        out[key+"strong"] += ns
        out[key+"inliers"] += n
        if n < max(8, .19*len(ids), .52*ns):
            reason = "support"
        elif any(_n(ok[group]) < max(1., .15*len(group)) for group in groups):
            reason = "band"
        else:
            e = residual[accepted]
            center = float(np.median(e))
            sigma = max(.1, float(np.median(abs(e-center)))*1.4826)
            drift = float(np.median(abs(code[accepted]-patch.reference[accepted])))
            reason = ("median" if abs(center) >= .5 else "sigma" if sigma >= .50 else
                      "drift" if drift > .24 else "supported")
            out[key+"abs_center_millipx_sum"] += _m(abs(center))
            out[key+"sigma_millipx_sum"] += _m(sigma)
            out[key+"drift_millipx_sum"] += _m(drift)
            out[key+"residual_tests"] += 1
        passed += int(reason == "supported")
        out[key+reason] += 1
    out["patch.two_seed_supports"] += int(passed >= 2)


def _details(probe, first, now, prior, outcome):
    guard = probe.guard
    bodies = [_body(roi) for roi in guard.outline]
    out = Counter(challenges=1)
    support, centers, hot = [], [], []
    out["packed" if guard.packed is not None else "portable"] += 1
    for eye, body in enumerate(bodies):
        counts = Counter()
        a, field, mask, adjacent = _hot(guard, eye, first, now, prior,
                                      outcome == "global", counts)
        raw_body, touch, rows = _scope(guard, eye, mask, body, counts)
        _background(a, field, adjacent, raw_body, touch, counts)
        support.append(rows)
        centers.append(field[1])
        hot.append(bool(mask.any()))
        out.update({EYES[eye]+"."+name: n for name, n in counts.items()})
    out["hot."+("none", "left", "right", "both")[int(hot[0])+2*int(hot[1])]] += 1
    stage, projected, area = _seed(support, bodies, out)
    global_veto = max(map(abs, centers)) > 4.
    broad = not global_veto and any(hot) and (
        projected/bodies[0].size >= .08 or area == 0 or area/bodies[0].size >= .22)
    if (global_veto != (outcome == "global") or
            (broad and outcome != "broad" and area != 0) or
            (outcome == "broad" and not broad) or
            (not global_veto and not broad and stage != "clear" and outcome != "motion")):
        out["seed.disposition.disagreement"] += 1
    if outcome == "motion" and stage == "clear":
        # This may be a fitted hull against fixed zones or a later margin.
        # Do not attribute either kind of rejection to a raw seed overlap.
        out["seed.possible_post_fit"] += 1
    if any(hot) and projected == 0:
        out["seed.unmapped"] += 1
    _native(first, now, bodies, [a[0] for a in support], centers, out)
    engine = getattr(getattr(probe, "lock", None), "engine", None)
    _patches(getattr(engine, "patch", None), now, out)
    return out


def _record(probe, anchor, frame, previous, outcome, stats):
    changes = Counter({"audit.calls": 1, "outcome."+outcome: 1})
    try:
        arrays = _bound(probe, anchor, frame, previous)
        result = _details(probe, *arrays, outcome)
        changes.update({outcome+"."+key: int(n) for key, n in result.items()})
        changes["audit.complete"] += 1
    except _Invalid as error:
        changes["audit.invalid."+error.args[0]] += 1
    except Exception:
        # Unknown error strings, addresses and tracebacks are never exported.
        changes["audit.errors"] += 1
    for key, number in changes.items():
        stats[key] = stats.get(key, 0)+int(number)


@contextmanager
def observe(probe, anchor, frame, stats, *, previous=None):
    """Observe exactly one Probe.challenge call without a policy override.

    Pass the last verified discovery frame (8th), current wire frame and an
    initially empty counter or dict. Optional previous must be the immediately
    preceding exposure, including correct generation and frame-number wrap.
    The context intentionally does not replace the caller's exception.
    """
    outcome = "ok"
    try:
        yield
    except BaseException as error:
        arg = error.args[0] if error.args else None
        outcome = OUTCOME.get(arg, "other") if type(arg) is str else "other"
        raise
    finally:
        _record(probe, anchor, frame, previous, outcome, stats)
