"""One low-memory local decision test. No board, files or stored observations."""
from dataclasses import replace
from math import cos, sin
import json
from zlib import crc32

from fixture import A3, ORIGIN, cv2, diagnose, np, obs, scene, run
from geometry_v11.v20 import wire
from geometry_v11.v20.farcheck import Tape, separate, check_joined
from geometry_v11.v20.farcheck.native import _native


def check(test, reason):
    if not test:
        raise AssertionError(reason)


def reject(fn, why):
    try:
        fn()
    except ValueError as ex:
        check(str(ex) == why, (str(ex), why))
        return
    raise AssertionError(why)


def show(label, result):
    ref = result["reference"]
    print(f"{label:23s} {result['status']:30s} Z={ref.get('axial_mm', 0.):8.2f}",
          " ".join((f"{name}={ch['delta_mm']:+.2f}" if 'delta_mm' in ch else f"{name}=--")
                   for name, ch in result["channels"].items() if name in ("grid", "trusted", "refined")))
    check(not result["can_publish"] and not result["verified_metric"], "diagnostic_only")
    json.dumps(result, allow_nan=False)


def verify_ruler():
    # Exercise the actual interval envelope, including correlated worst-case
    # heights, off-axis rays and displaced mechanical datums.
    rng = np.random.default_rng(20261227)
    for _ in range(128):
        r = rng.uniform(970., 3150.)
        h1, h2 = rng.uniform(200., 750., 2)
        ar = rng.uniform(-.30, .30)
        az = rng.uniform(-.18, .18)
        centre = np.asarray(ORIGIN) + [r*sin(ar), (h1-h2)*cos(az)-r*cos(ar)*sin(az),
                                      (h1-h2)*sin(az)+r*cos(ar)*cos(az)]
        ray = centre/np.linalg.norm(centre)
        normal = np.cross(ray, [0., 1., 0.])
        normal /= np.linalg.norm(normal)
        ray = cos(.001)*ray + sin(.001)*normal
        a = tuple(float(x) for x in np.asarray(ORIGIN) + [1., .5, 1.])
        s = Tape(float(r+rng.uniform(-3., 3.)), float(h1+2.), float(h2-2.), a,
                 True, 3., 2., 1.5, .1, 1.)
        low, high = s.reference(ray)["axial_interval_mm"]
        check(low <= centre[2] <= high, "ruler_envelope")
    print("128 external-ruler perturbations contained")


def native_envelope():
    # Diagnostic ID and documentation network. These frames exercise the
    # internal transport checks only, never the physical approval registry.
    profile = wire.Profile(0x7f20ee01, 1, 1, False, ("192.0.2.1", 52010))
    rows = []
    pixels = np.zeros((obs.H, obs.W), wire.DTYPE)
    pixels["disp_q"] = 741
    pixels["conf"] = 0x82
    for i in range(8):
        pixels["raw_left"][0, 0], pixels["raw_right"][0, 0] = i+1, i+9
        payload = pixels.tobytes()
        rows.append(wire.Frame(profile, (0xfffffffc+i) & 0xffffffff, (i+1)*648750,
                               20, 865, 865, crc32(payload), 0, 0, 648680,
                               .20*i, .20*i+.15, 1, *wire.unpack(payload, True)))
    _native(rows, profile, 2)
    reject(lambda: _native([replace(rows[0], crc=0), *rows[1:]], profile, 2),
           "invalid_native_pixels")
    reject(lambda: _native([rows[0], rows[0], *rows[2:]], profile, 2), "not_contiguous_full_stereo")
    reject(lambda: _native(rows, profile, 3), "frame_period_or_mode")
    print("diagnostic FULL frame CRC, mode, temporal sequence and wrap checked")


def protection():
    # All simulations below use the same observed pixels; no output is fed back.
    data, _ = scene()
    tape = data["tape"]
    no_metric = diagnose(**dict(data, tape=replace(tape, independent=False)))
    check(no_metric["status"] == "independent_scale_unavailable", "self_range")
    for field in ("origin_bound_mm", "ray_bound_mrad", "target_bound_mm"):
        val = diagnose(**dict(data, tape=replace(tape, **{field: None})))
        check(val["status"] == "independent_scale_unavailable", "missing_bound")
    tiny = diagnose(**dict(data, tape=replace(tape, ray_bound_mrad=1e-8)))
    check(tiny["status"] == "ray_bound_inconsistent", "observed_centre_drift")
    wide = diagnose(**dict(data, tape=replace(tape, horizontal_mm=3030., horizontal_bound_mm=50.)))
    check(wide["status"] == "reference_too_wide", "overstated_precision")
    show("tape +/-50 mm", wide)
    narrow = diagnose(**dict(data, tape=replace(tape, horizontal_mm=3030., horizontal_bound_mm=8.)))
    check(narrow["status"] == "insufficient_or_inconclusive", "overlap")
    check(narrow["channels"]["trusted"]["centre_d_px"] == wide["channels"]["trusted"]["centre_d_px"],
          "ruler_leaked_into_plane")
    show("interval overlaps", narrow)
    moved = data["raw_corners"].copy()
    moved[4, 1] += [2., .2]
    reject(lambda: diagnose(**dict(data, raw_corners=moved)), "moving_board")
    reject(lambda: diagnose(**dict(data, raw_corners=data["raw_corners"][:, ::-1])),
           "eye_order_or_invalid_disparity")
    reject(lambda: diagnose(**dict(data, confidence=None)), "native_q6_and_confidence_required")
    reject(lambda: diagnose(**dict(data, q6=data["q6"][:, ::2])), "native_q6_and_confidence_required")
    missing = diagnose(**dict(data, q6=None, confidence=None))
    check(missing["status"] == "insufficient_or_inconclusive"
          and missing["channels"]["optical"]["status"] == "inside_observed_1pct", "raw_only")
    other_card = obs.Card(A3.width_mm*1.01, A3.height_mm*1.01)
    shifted = diagnose(**dict(data, card=other_card))
    check(abs(shifted["reference"]["axial_mm"]-missing["reference"]["axial_mm"]) < .001
          and abs(shifted["geometry"]["left_pnp_apparent_z_mm"] /
                  missing["geometry"]["left_pnp_apparent_z_mm"] - 1.01) < .0001, "card_scale_leak")
    reject(lambda: check_joined(A3, tape, (), profile=None, receipt=None, encoded_reply=None,
                                 expected_build_id=0, review_sha256=""), "metric_profile_required")
    print("ambiguous scale, absent bounds, missing Q6, pitch/ordering/profile rejection checked")


def main():
    check(cv2.getNumThreads() == 1, "single_thread")
    verify_ruler()
    native_envelope()
    protection()
    clean = run()
    show("control", clean)
    check(clean["status"] == "inside_observed_1pct", "control")
    posed = run(r=2040., pitch=11., off_axis=9., board_tilt=(6., 11., 2.), height=312.)
    show("tilted off-axis", posed)
    print("off-axis", posed["reference"], posed["geometry"])
    check(posed["status"] == "inside_observed_1pct" and
          abs(posed["reference"]["axial_mm"] - 2040.) > 20., "ground_is_not_z")
    optical = run(cx_error=.20)
    show("right +.20 px", optical)
    check(optical["channels"]["grid"]["status"] == "outside_1pct"
          and optical["channels"]["refined"]["status"] == "outside_1pct", "horizontal_020")
    shifted = run(native_bias=-.20)
    show("Q6 only -.20 px", shifted)
    check(shifted["channels"]["grid"]["status"] == "inside_observed_1pct"
          and shifted["channels"]["refined"]["status"] == "outside_1pct", "matching_only")
    reject(lambda: run(vertical_error=.60), "vertical_inconsistent")
    reject(lambda: run(card=obs.Card(240.,168.)), "landscape_pitch")
    posed_data = []
    for r in (1000., 2000., 3000.):
        measured = run(r=r, cx_error=.20, ratio=241./240.)
        posed_data.append(measured)
        show(f"cx+.20 & B/k at {r:g}", measured)
    check(posed_data[0]["status"] == "inside_observed_1pct" and
          posed_data[-1]["status"] == "outside_1pct", "scale_offset_cancellation")
    for channel in ("grid", "refined"):
        decomp = separate(posed_data, channel)
        print(channel, "joint bounds", decomp)
        check(decomp["status"] == "diagnostic_only" and not decomp["zero_offset_possible"]
              and not decomp["nominal_pair_possible"], "offset_not_detected")
    check(separate([clean]*3, "refined")["status"] == "insufficient_distance_diversity", "repeat")
    reject(lambda: separate([*posed_data, clean], "trusted"), "mixed_camera_or_grid")
    reject(lambda: separate([*posed_data, dict(posed_data[0], source="different")], "grid"),
           "mixed_camera_or_grid")
    for mode in ("lrc_rejected", "unrefined", "hole"):
        weak = run(confidence=mode)
        show(mode, weak)
        channels = weak["channels"]
        check(channels["coded"]["status"] == "inside_observed_1pct" and
              channels["refined"]["status"] == "insufficient_spatial_or_temporal_support" and
              weak["status"] == "insufficient_or_inconclusive", "confidence_failure")
    try:
        import psutil
        memory = psutil.Process().memory_info()
        if hasattr(memory, "peak_wset"):
            print("peak MiB", round(memory.peak_wset/2**20, 2))
    except ImportError:
        pass
    print("PASS synthetic geometric audit, no stored or physical samples")


if __name__ == "__main__":
    main()
