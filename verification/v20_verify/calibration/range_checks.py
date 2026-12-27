"""Deterministic sensitivity and non-observability checks, exclusively synthetic."""
import argparse
from copy import deepcopy
import json
import os

from range_review import cv2, range_audit as audit
import numpy as np
from geometry_v11.v20.calibration import warp
from geometry_v11.v20.calibration.observations import Card


SYNTHETIC = ("analytic02", "327bf2ee86629d92218ef904fe0b32c2d3e5a68509fdefb12576d4a4e38cc344")


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def rejected(fn, reason):
    try:
        fn()
    except ValueError as error:
        check(str(error) == reason, (str(error), reason))
        return
    raise AssertionError("expected rejection " + reason)


def pinhole(depths, f=1152.):
    """Ideal, independently projected points. No camera fit, no rendering or file I/O."""
    card = Card(240., 168.)
    baseline = 30.4
    k = [[f, 0., 640.], [0., f, 360.], [0., 0., 1.]]
    eye = np.eye(3).tolist()
    iris = [0.] * 5
    cal = dict(size=[1280, 720], train=16, K1=k, K2=k, D1=iris, D2=iris, R=eye, R1=eye, R2=eye,
               baseline_mm=baseline, T=[[-baseline], [0.], [0.]],
               **warp.matrices(f, 640., 360., baseline))
    base = card.object().astype(float)[:, :2] - [96., 60.]
    pairs = []
    for (u, v), z in zip(((580, 296), (713, 350), (646, 400), (672, 445)), depths, strict=True):
        left = base * (f/z) + [u, v]
        pairs.append([left, left - [f*baseline/z, 0.]])
    y, x = np.mgrid[:46, :81]
    grid = np.stack((x, y, x, y), axis=-1) * 256
    return card, np.array(pairs), cal, grid.astype("<i2").tobytes()


def stats(result, key):
    return result["equal_weight_pose_medians"][key]["median"]


def q4(result):
    return stats(result, "q4_d_error_px")


def show(name, result):
    print(f"{name:24s} {result['status']:31s}", *(f"{v:10.5f}" for v in (
        stats(result, "raw_right_dx_px"), q4(result), stats(result, "grid_delta_d_px"),
        result["all_corners"]["q4_dy_px"]["p95_abs"], stats(result, "equivalent_scale_pct"))))
    check(not result["can_publish"] and not result["verified_metric"] and
          not result["independent_scale_identified"], "diagnostics_cannot_publish")
    json.dumps(result, allow_nan=False)


def projection_limits():
    same_z = pinhole([750.] * 4)
    one_depth = audit.analyze(*same_z)
    check(one_depth["decomposition"]["status"] == "insufficient_disparity_spread", "same_z")
    varied = pinhole([650., 750., 825., 910.])
    original = audit.analyze(*varied)
    check(abs(q4(original)) < 1e-5, "ideal_projection")
    # Only the assumed camera changes. In a frontal plane Z solved from L
    # is proportional to f. Hence the wrong f passes a horizontal check.
    perturbed = pinhole([650., 750., 825., 910.], f=1152.*1.01)[2]
    wrong_f = audit.analyze(varied[0], varied[1], perturbed, varied[3])
    ratio = stats(wrong_f, "axial_left_rect_mm") / stats(original, "axial_left_rect_mm")
    check(abs(ratio-1.01) < 1e-6 and abs(q4(wrong_f)) < 1e-5, "common_focal_alias")
    show("frontal common f +1%", wrong_f)
    too_near = audit.analyze(*pinhole([335., 345., 350., 355.]))
    check("outside_d96" in too_near["flags"] and too_near["status"] == "indeterminate", "D96")
    rejected(lambda: audit.analyze(*pinhole([3000.]*4)), "landscape_pitch")
    rejected(lambda: Card(244., 168.), "card_scale_or_anisotropy")
    print("projective aliases checked; shared f +1% apparent axial ratio", ratio)


def shifted_baseline(cal, scale):
    out = deepcopy(cal)
    out["baseline_mm"] *= scale
    out["T"] = (np.asarray(out["T"]) * scale).tolist()
    p = out["P1"]
    out.update(warp.matrices(p[0][0], p[0][2], p[1][2], out["baseline_mm"]))
    return out


def exercise(data):
    card, raw, cal, grid = data
    ref = audit.analyze(*data, corners=True)
    check(ref["tested_corner_count"] == 216 and ref["tested_pose_count"] == 4 and
          all(len(p["corner_columns"]["q4_d_error_px"]) == 54 for p in ref["per_pose"]), "corner_count")
    check(ref["status"] == "no_large_signature_observed", "control")
    show("control", ref)
    print("pose medians", [p["stats"]["q4_d_error_px"]["median"] for p in ref["per_pose"]])
    print("control Q4", ref["all_corners"]["q4_d_error_px"], "budget", ref["sensitivity"])
    print("control offset/scale", ref["decomposition"].get("all_four"),
          "omission", ref["decomposition"].get("leave_one_pose_out_span"))

    def variant(name, xy=(0., 0.), *, focal=1.):
        points = raw.copy()
        points[:, 1] += xy
        cx = cal["K2"][0][2]
        points[:, 1, :, 0] += (points[:, 1, :, 0]-cx)*(focal-1.)
        result = audit.analyze(card, points, cal, grid)
        show(name, result)
        for a, b in zip(ref["per_pose"], result["per_pose"], strict=True):
            check(a["left_only"] == b["left_only"] and a["z_span_mm"] == b["z_span_mm"],
                  "right_eye_leaked_into_pnp")
        return result

    for dx in (.20, -.20):
        shifted = variant(f"RAW right x {dx:+.2f}", (dx, 0.))
        check(shifted["status"] == "coherent_horizontal_warning" and
              abs(q4(shifted)-q4(ref)+dx) < .04, "horizontal_sensitivity")
        check(abs(stats(shifted, "raw_right_dx_px")-stats(ref, "raw_right_dx_px")-dx) < 1e-8,
              "raw_right_sign")
        check(abs(shifted["all_corners"]["q4_dy_px"]["p95_abs"] -
                  ref["all_corners"]["q4_dy_px"]["p95_abs"]) < .04, "horizontal_vertical_separation")
        if dx > 0:
            print("shifted pose medians", [p["stats"]["q4_d_error_px"]["median"] for p in shifted["per_pose"]])
            print("shifted Q4", shifted["all_corners"]["q4_d_error_px"], "offset/scale",
                  shifted["decomposition"].get("all_four"), "omission",
                  shifted["decomposition"].get("leave_one_pose_out_span"))
    y = variant("RAW right y +0.20", (0., .20))
    check(abs(q4(y)-q4(ref)) < .04 and stats(y, "q4_dy_px") < -.13, "vertical_signature")
    high_y = variant("RAW right y +0.60", (0., .60))
    check("vertical_residual" in high_y["flags"], "vertical_warning")
    focal = variant("RAW right fx +0.2%", focal=1.002)
    check(not focal["same_sign"] and focal["status"] == "pose_dependent_warning", "field_variation")
    # A +3/16 source-node change shifts a pulled-back feature left, opposite
    # to a RAW principal point injection. This copy never reaches disk.
    moved = np.frombuffer(grid, dtype="<i2").reshape(46, 81, 4).copy()
    moved[..., 2] += 3
    q = audit.analyze(card, raw, cal, moved.tobytes())
    show("grid right x +3/16", q)
    check(abs(q4(q)-q4(ref)-.1875) < .04 and
          stats(q, "ideal_d_error_px") == stats(ref, "ideal_d_error_px"), "q4_only_effect")

    k = 1.01
    larger = Card(card.width_mm*k, card.height_mm*k)
    held_only = audit.analyze(larger, raw, cal, grid)
    b_only = audit.analyze(card, raw, shifted_baseline(cal, 1/k), grid)
    shared = audit.analyze(larger, raw, shifted_baseline(cal, k), grid)
    for name, result in (("held ruler +1%", held_only), ("baseline /1.01", b_only),
                         ("common scale +1%", shared)):
        show(name, result)
    check(held_only["status"] == "coherent_horizontal_warning" and
          abs(q4(held_only)-q4(b_only)) < .001, "baseline_card_alias")
    check(abs(q4(shared)-q4(ref)) < .001 and
          abs(stats(shared, "axial_left_rect_mm")/stats(ref, "axial_left_rect_mm") - k) < 1e-5,
          "shared_scale_alias")
    # A physically plausible cancellation. A 1 mm equivalent width error
    # changes the fitted B by ~0.4%, masking a horizontal shift near the
    # calibration board while leaving a substantial far-range error.
    factor = 1. + 1./card.width_mm
    both = raw.copy()
    both[:, 1, :, 0] += .20
    coupled = audit.analyze(card, both, shifted_baseline(cal, 1./factor), grid)
    show("RAW x+.20 & B/scale", coupled)
    fb = ref["fit_fb_mm_px"]
    if_ideal = (fb/factor)/(fb/3000.-.2)-3000.
    print("coupled pose medians", [p["stats"]["q4_d_error_px"]["median"] for p in coupled["per_pose"]])
    print("coupled model", coupled["decomposition"].get("all_four"),
          "hypothetical pure rectified 3m delta mm", if_ideal)
    check(coupled["status"] == "no_large_signature_observed" and if_ideal > 30. and
          not coupled["sensitivity"]["target_accuracy_proven"], "false_negative_must_not_certify")
    misplaced = raw.copy()
    misplaced[0, 0, 10, 0] += 4.
    uncertain = audit.analyze(card, misplaced, cal, grid)
    check("left_pose_uncertain" in uncertain["flags"] and uncertain["status"] == "indeterminate",
          "unreliable_left_pose")
    rejected(lambda: audit.analyze(card, raw[:, ::-1], cal, grid), "eye_order_or_correspondence")
    rejected(lambda: audit.analyze(card, raw[:, :, ::-1], cal, grid), "landscape_pitch")
    rejected(lambda: audit.analyze(card, raw[:3], cal, grid), "require_four_corner_pairs")
    rejected(lambda: audit.analyze(card, raw[[0, 1, 2, 2]], cal, grid), "repeated_pose")
    rejected(lambda: audit.analyze(card, raw, cal, grid[:-2]), "wrong_grid_bytes")
    print("eye/ordering/count/grid/left-fit checks passed")
    return ref


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analytic02", action="store_true", help="read pinned synthetic run analytic02")
    parser.add_argument("--synthetic-review", nargs=2, metavar=("RUN", "REVIEW_SHA256"),
                        help="newly generated synthetic review and its digest")
    args = parser.parse_args()
    if args.analytic02 and args.synthetic_review:
        parser.error("choose one synthetic run")
    check(cv2.getNumThreads() == 1, "single_thread_required")
    print(f"{'variant':24s} {'result':31s}      RAWdx      Q4_dd   grid_dd    |dy|95   scale(%)")
    projection_limits()
    seal = SYNTHETIC if args.analytic02 else args.synthetic_review
    if seal:
        checked = audit.audit_review(*seal, simulated=True)
        data = audit.sealed_inputs(*seal, simulated=True)
        rejected(lambda: audit.sealed_inputs(seal[0], "0"*64, simulated=True), "wrong_review_digest")
        rejected(lambda: audit.sealed_inputs(*seal, simulated=False), "unexpected_review")
        ref = exercise(data)
        check(ref["per_pose"][0]["stats"] == checked["per_pose"][0]["stats"], "sealed_disagreement")
        print("synthetic evidence validated", seal[1], checked["grid_sha256"])
    else:
        exercise(pinhole([650., 750., 825., 910.]))
        print("pinhole smoke only. Use --analytic02 for the trained warp32 run.")
    if os.name == "nt":
        try:
            import psutil
            peak = psutil.Process().memory_info().peak_wset / 2**20
            print(f"peak working set {peak:.2f} MiB")
            check(peak < 350., "memory_limit")
        except ImportError:
            print("peak working set not available")
    print("PASS synthetic diagnostics only")


if __name__ == "__main__":
    main()
