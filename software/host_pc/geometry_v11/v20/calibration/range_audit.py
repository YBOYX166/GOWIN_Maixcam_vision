"""Read-only horizontal consistency audit for sealed PG200 stereo calibration.

The 16 training observations are never re-fit. Only left RAW corners determine
the held camera pose. No parameter estimate here can register a camera, modify
a receipt, install a table or change the metrology solver.
"""
from hashlib import sha256
import json
from zlib import crc32

import cv2
import numpy as np

from . import binding, bound_review, optics, review, storage, warp
from .observations import Card, HELD, SIZE, SLOTS, VERSION, canonical, need


# Engineering sensitivity, not a new release gate. At negative disparity error
# -d*epsilon/(1+epsilon), the point estimate Z grows by exactly epsilon.
TARGET_MM = 3000.
EPSILON = .01


def sealed_inputs(run, review_sha256, *, simulated):
    """Read the pinned, completed review. Actual data require bound RAW evidence."""
    need(type(simulated) is bool, "explicit_mode")
    folder = storage.folder(run)
    receipt = review.read(run)
    need(receipt.digest == review_sha256, "wrong_review_digest")
    checked = json.loads(receipt.body)
    entry = checked["candidate"]
    need(entry["simulated"] is simulated and entry["run"] == run and
         entry["registered"] is False and entry["calib_id"] == 0 and
         checked["physical_review"] is False and checked["verified_metric"] is False and
         entry["schema"] == VERSION and tuple(entry["reserved_poses"]) == HELD and
         tuple(entry["fit_poses"]) == review.TRAIN and checked["validation"]["heldout"] == len(HELD),
         "unexpected_review")
    training = review._read(folder/"training.json")
    need(sha256(training).hexdigest() == checked["training_sha256"] and
         json.loads(training) == entry, "changed_training")
    grid = receipt.grid
    need(sha256(grid).hexdigest() == entry["warp"]["grid_sha256"] and
         crc32(grid) == entry["warp"]["grid_crc32"] == entry["hardware"]["GRID_CRC"],
         "changed_grid")
    bound = "input_schema" in entry
    need(bound or simulated, "unbound_field_review")
    source = bound_review.source if bound else review._source
    need(entry["source"] == source() and entry["inputs"] == review._manifest(folder),
         "changed_source_or_inputs")
    card = Card(**entry["card"])
    if bound:
        pin = binding.check_candidate(entry)
        rows, proof = binding.records(run, card, simulated=simulated)
        need(proof.pin == pin and proof.before.hex() == entry["raw_status"], "changed_raw_evidence")
    else:
        rows = storage.load(run, card, simulated=True)
    need(len(rows) == SLOTS and all(row.epoch == entry["raw_epoch"] and
         row.swap is entry["swap"] and tuple(entry["peer"]) == row.peer for row in rows),
         "inconsistent_calibration_set")
    need(entry["inputs"] == review._manifest(folder) and source() == entry["source"] and
         review.read(run) == receipt and review._read(folder/"training.json") == training,
         "changed_during_read")
    cal = entry["optics"]
    fb = float(cal["P1"][0][0]) * cal["baseline_mm"]
    need(round(64.*fb) == entry["hardware"]["FB_MM_Q6"], "changed_fb_q6")
    return card, np.stack([rows[i-1].points for i in HELD]), cal, grid


def _camera(cal):
    need(tuple(cal["size"]) == SIZE and cal["train"] == len(review.TRAIN), "fitted_720p_only")
    c = {key: np.asarray(cal[key], dtype=float)
         for key in "K1 K2 D1 D2 R T R1 R2 P1 P2".split()}
    c["T"] = c["T"].reshape(3)
    b = float(cal["baseline_mm"])
    f, cx, cy = c["P1"][0, 0], c["P1"][0, 2], c["P1"][1, 2]
    ideal = warp.matrices(f, cx, cy, b)
    need(all(np.isfinite(m).all() for m in c.values()) and f > 0 and b > 0 and
         all(np.allclose(c[k], ideal[k], rtol=0., atol=1e-6) for k in ("P1", "P2")) and
         np.allclose(c["R2"] @ c["R"], c["R1"], rtol=0., atol=1e-6) and
         np.allclose(c["R2"] @ c["T"], [-b, 0., 0.], rtol=0., atol=1e-6),
         "inconsistent_rectification")
    return c, float(f*b)


def _px(xyz, k, d):
    return cv2.projectPoints(xyz, np.zeros(3), np.zeros(3), k, d)[0].reshape(-1, 2)


def _left_only(objects, left, c, fb, budget):
    """Solve the plane from RAW L only. No RHS data, disparity or stereo depth."""
    k, d = c["K1"], c["D1"]
    ok, rv, tv = cv2.solvePnP(objects, left, k, d)
    need(ok, "left_pnp_failed")
    count, rotations, translations, _ = cv2.solvePnPGeneric(
        objects, left, k, d, flags=cv2.SOLVEPNP_IPPE)
    need(count >= 1, "left_planar_degeneracy")
    candidates = []
    for r, t in [(rv, tv), *zip(rotations, translations, strict=True)]:
        r, t = cv2.solvePnPRefineLM(objects, left, k, d, r.copy(), t.copy())
        xyz = objects @ cv2.Rodrigues(r)[0].T + t.ravel()
        rect = xyz @ c["R1"].T
        if not (np.isfinite(xyz).all() and min(xyz[:, 2].min(), rect[:, 2].min()) > 0):
            continue
        residual = left - _px(xyz, k, d)
        rms = float(np.sqrt(np.mean(np.sum(residual**2, axis=1))))
        candidates.append((rms, xyz, rect, residual))
    need(candidates, "left_cheirality")
    candidates.sort(key=lambda row: row[0])
    rms, xyz, rect, residual = candidates[0]
    # If two near-tied positive-depth poses differ at the target sensitivity,
    # do not pick the candidate with the more favorable right-eye residual.
    alternatives = [float(np.max(np.abs(fb/other[:, 2] - fb/rect[:, 2])))
                    for error, _, other, _ in candidates[1:] if error-rms <= budget/2.]
    info = dict(rms_px=rms, near_tie_max_d_px=max(alternatives, default=0.))
    info["uncertain"] = rms > .40 or info["near_tie_max_d_px"] >= budget
    return xyz, rect, residual, info


def _stats(array):
    a = np.asarray(array)
    center = float(np.median(a))
    return dict(median=center, mad=float(np.median(np.abs(a-center))),
                p95_abs=float(np.percentile(np.abs(a), 95)), max_abs=float(np.max(np.abs(a))))


def _errors(pair, objects, c, maps, fb, budget):
    left, right = (canonical(side, allow_reverse=False) for side in pair)
    need(np.median(left[:, 0]-right[:, 0]) > 2., "eye_order_or_correspondence")
    xyz, rect, left_error, fit = _left_only(objects, left, c, fb, budget)
    rhs = xyz @ c["R"].T + c["T"]
    need(rhs[:, 2].min() > 0., "right_cheirality")
    raw_error = right - _px(rhs, c["K2"], c["D2"])
    corrected, q4 = [], []
    for idx, raw in enumerate((left, right)):
        k, d, rotation, projection = (c[key+str(idx+1)] for key in "KDRP")
        uv = cv2.undistortPoints(raw, k, d, R=rotation, P=projection).reshape(-1, 2)
        corrected.append(uv)
        q4.append(optics.inverse_q4(maps[:, :, idx], raw, uv))
    expected = fb / rect[:, 2]
    ideal = corrected[0] - corrected[1]
    actual = q4[0] - q4[1]
    need(np.all(np.isfinite(actual)) and np.all(actual[:, 0] > 2.), "invalid_disparity_or_order")
    err = actual[:, 0] - expected
    return fit, dict(
        axial_left_rect_mm=rect[:, 2], expected_d_px=expected, q4_d_px=actual[:, 0],
        raw_left_dx_px=left_error[:, 0], raw_left_dy_px=left_error[:, 1],
        raw_right_dx_px=raw_error[:, 0], raw_right_dy_px=raw_error[:, 1],
        ideal_d_error_px=ideal[:, 0]-expected, q4_d_error_px=err,
        grid_delta_d_px=actual[:, 0]-ideal[:, 0], q4_dy_px=actual[:, 1],
        equivalent_scale_pct=100.*err/expected,
        apparent_z_error_pct=100.*(expected/actual[:, 0]-1.))


def _line(disparities, errors, target_d):
    """First-order *diagnostic*, equal weight per pose, not per corner."""
    x, y = np.asarray(disparities), np.asarray(errors)
    estimates = []
    for omitted in [None, *range(len(HELD))]:
        mask = np.arange(len(HELD)) != omitted if omitted is not None else slice(None)
        a, b = x[mask], y[mask]
        # Four almost equidistant poses cannot separate offset and scale.
        if np.ptp(a) < .10*np.median(a):
            return dict(status="insufficient_disparity_spread", correction_usable=False)
        centered = a-a.mean()
        slope = float((centered @ (b-b.mean())) / (centered @ centered))
        offset = float(b.mean()-slope*a.mean())
        estimates.append(dict(omitted=None if omitted is None else HELD[omitted],
                              offset_px=offset, scale_pct=100.*slope,
                              max_pose_residual_px=float(np.max(abs(b-offset-a*slope))),
                              hypothetical_target_d_error_px=float(offset+slope*target_d)))
    loo = {}
    for key in ("offset_px", "scale_pct", "hypothetical_target_d_error_px"):
        values = [row[key] for row in estimates[1:]]
        loo[key] = [min(values), max(values)]
    return dict(status="diagnostic_only", correction_usable=False, all_four=estimates[0],
                leave_one_pose_out=estimates[1:], leave_one_pose_out_span=loo)


def _coupling(width_mm, nominal, bias, target_d):
    """Stress test a ±1 mm equivalent scale uncertainty, not an error bar.

    If d_error = offset + s*d, each view implies an offset and a target
    residual. Four nearby distances give little leverage against such a
    nuisance term. Preserve both counterfactuals even for a clean control.
    """
    rows = []
    for delta_mm in (-1., 0., 1.):
        s = delta_mm / width_mm
        intercepts = bias - s*nominal
        rows.append(dict(equivalent_width_delta_mm=delta_mm,
                         assumed_relative_slope_pct=100.*s,
                         implied_median_offset_px=float(np.median(intercepts)),
                         implied_offset_span_px=float(np.ptp(intercepts)),
                         implied_target_residual_px=float(np.median(intercepts)+s*target_d)))
    return rows


def analyze(card, held_raw, calibration, payload, *, corners=False):
    """Array-only challenge, shape (4, 2, 54, 2); no claims of input provenance.

    Signed residual convention: observed minus projected. Positive RAW right
    x tends to reduce left-minus-right disparity and inflate reconstructed Z.
    """
    raw = np.asarray(held_raw, dtype=float)
    need(type(card) is Card and raw.shape == (len(HELD), 2, 54, 2) and np.isfinite(raw).all(),
         "require_four_corner_pairs")
    need(len({pair.tobytes() for pair in raw}) == len(HELD), "repeated_pose")
    c, fb = _camera(calibration)
    target_d = fb / TARGET_MM
    budget = target_d * EPSILON / (1.+EPSILON)
    maps = warp.expand(payload)
    objects = card.object().astype(float)
    poses, rows = [], []
    for index, pair in zip(HELD, raw, strict=True):
        fit, e = _errors(pair, objects, c, maps, fb, budget)
        rows.append(e)
        view = dict(slot=index, left_only=fit, count=len(objects),
                    z_span_mm=[float(min(e["axial_left_rect_mm"])), float(max(e["axial_left_rect_mm"]))],
                    in_d96=int(np.count_nonzero(e["q4_d_px"] < 96.)),
                    stats={key: _stats(series) for key, series in e.items()})
        if corners:
            # Index 9*r+c after the orientation check. No raw images, no asset locations.
            view["corner_columns"] = {key: series.tolist() for key, series in e.items()}
        poses.append(view)
    all_points = {name: np.concatenate([r[name] for r in rows]) for name in rows[0]}
    need(all(np.isfinite(v).all() for v in all_points.values()), "nonfinite_range_error")
    centers = {name: [p["stats"][name]["median"] for p in poses] for name in rows[0]}
    nominal = np.array(centers["expected_d_px"])
    bias = np.array(centers["q4_d_error_px"])
    vertical = _stats(all_points["q4_dy_px"])
    sign = bool(np.all(bias > 0.) or np.all(bias < 0.))
    over = int(np.count_nonzero(np.abs(bias) >= budget))
    flags = []
    if any(p["left_only"]["uncertain"] for p in poses):
        flags.append("left_pose_uncertain")
    if vertical["p95_abs"] > .40 or vertical["max_abs"] > .75:
        flags.append("vertical_residual")
    if any(p["in_d96"] < len(objects) for p in poses):
        flags.append("outside_d96")
    if flags:
        status = "indeterminate"
    elif sign and over == len(HELD):
        status = "coherent_horizontal_warning"
    elif over:
        status = "pose_dependent_warning"
    else:
        status = "no_large_signature_observed"
    zmin, zmax = min(all_points["axial_left_rect_mm"]), max(all_points["axial_left_rect_mm"])
    sensitivity = dict(axial_target_mm=TARGET_MM, ideal_d_px=target_d, target_accuracy_proven=False,
                       absolute_depth_fraction=EPSILON, negative_d_budget_px=budget,
                       delta_mm_if_d_minus_020=fb/(target_d-.20)-TARGET_MM,
                       delta_mm_if_d_plus_020=fb/(target_d+.20)-TARGET_MM,
                       common_card_scale_plus_1pct_delta_mm=TARGET_MM*.01,
                       hypothetical_coupling=_coupling(card.width_mm, nominal, bias, target_d),
                       axial_span_mm=[float(zmin), float(zmax)],
                       target_outside_observations=not (zmin <= TARGET_MM <= zmax))
    return dict(schema="PG200-720p-horizontal-audit-v1", input_source="unsealed_arrays",
                threshold_is_a_release_gate=False, can_publish=False, verified_metric=False,
                status=status, flags=flags, independent_scale_identified=False,
                tested_pose_count=len(HELD), tested_corner_count=len(bias)*len(objects),
                same_sign=sign, pose_count_over_sensitivity=over, sensitivity=sensitivity,
                fit_fb_mm_px=fb, grid_sha256=sha256(payload).hexdigest(),
                all_corners={key: _stats(v) for key, v in all_points.items()},
                equal_weight_pose_medians={key: _stats(v) for key, v in centers.items()},
                per_pose=poses, decomposition=_line(nominal, bias, target_d))


def audit_review(run, review_sha256, *, simulated, corners=False):
    """Read an explicitly named completed calibration. Never registers or rewrites it."""
    result = analyze(*sealed_inputs(run, review_sha256, simulated=simulated), corners=corners)
    result.update(input_source="synthetic_review" if simulated else "bound_field_review",
                  review_sha256=review_sha256)
    return result
