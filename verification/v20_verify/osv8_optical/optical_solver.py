"""Geometry candidates for one OSV8 empty burst and three static bursts.

The caller binds the calibration and the offline E98 replay. Seven-byte
layers carry no transport, timing, station, or physical identity credential.
No storage, capture or hardware adapter is invoked by this entry point.
"""
from itertools import combinations
import math
import os
from pathlib import Path
import site
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
sys.path[:0] = [str(HERE.parent / "intake"), str(ROOT / "software/host_pc"),
                str(ROOT / "verification/sim_python")]
sys.path.append(site.getusersitepackages())
import osc9_geometry as geometry  # numerical module only, no CLI or registry
from geometry_v11 import support_profile

CAMERA = ("fx", "fy", "cx", "cy", "d_cx", "baseline_mm")  # grid_replay.CAMERA
PAIR_KEYS = {"stops", "supported", "reason"}
FIT_KEYS = {"four_image_loops", "common_inliers", "p90_px"}
REPORT_KEYS = {"scope", "pairs", "supported_pairs", "cycle", "advisory_only",
               "metric_authorized", "identity_verified", "accuracy_verified"}


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _number(value):
    return type(value) in (float, int) and math.isfinite(value) and value >= 0.


def _print_evidence(report):
    """Extract fixed, non-metric fields only. No caller-provided text is echoed."""
    error = "invalid_print_report"
    _require(type(report) is dict and set(report) == REPORT_KEYS
             and report["scope"] == "local_print_only" and report["advisory_only"] is True
             and all(report[k] is False for k in
                     ("metric_authorized", "identity_verified", "accuracy_verified"))
             and type(report["pairs"]) is list and len(report["pairs"]) == 3, error)
    supported = 0
    for row, pair in zip(report["pairs"], combinations((1, 2, 3), 2), strict=True):
        _require(type(row) is dict and PAIR_KEYS <= set(row)
                 and type(row["stops"]) is list and row["stops"] == list(pair)
                 and all(type(k) is int for k in row["stops"])
                 and type(row["supported"]) is bool and type(row["reason"]) is str, error)
        yes = row["supported"]
        expected = PAIR_KEYS | ({"held_tiles_min"} if yes else set())
        if yes or FIT_KEYS.intersection(row):
            expected |= FIT_KEYS
            _require(FIT_KEYS <= set(row) and type(row["four_image_loops"]) is int
                     and type(row["common_inliers"]) is int
                     and 8 <= row["common_inliers"] <= row["four_image_loops"]
                     and _number(row["p90_px"]) and row["p90_px"] <= 2., error)
        _require(set(row) == expected and (row["reason"] == "repeatable_local_print") == yes, error)
        if yes:
            _require(type(row["held_tiles_min"]) is int and row["held_tiles_min"] >= 4, error)
            supported += 1
    cycle = report["cycle"]
    _require(type(report["supported_pairs"]) is int and report["supported_pairs"] == supported
             and type(cycle) is dict and type(cycle.get("state")) is str, error)
    state = cycle["state"]
    allowed = ("consistent", "inconsistent", "no_shared_area", "unstable_transfer")
    _require(state in (allowed if supported == 3 else ("not_tested",)), error)
    if state in ("consistent", "inconsistent"):
        # The print module rounds p90 only after classifying the cycle.
        _require(set(cycle) == {"state", "p90_px"} and _number(cycle["p90_px"]) and
                 (cycle["p90_px"] <= 2. if state == "consistent" else cycle["p90_px"] >= 2.), error)
    else:
        _require(set(cycle) == {"state"}, error)
    return dict(supported_pairs=supported, cycle=state, all_three_consistent=state == "consistent",
                advisory_only=True, identity_verified=False)


def _inputs(layers, camera):
    _require(type(layers) in (tuple, list) and len(layers) == 4
             and all(type(group) in (tuple, list) and len(group) == 8 for group in layers),
             "four_eight_pair_groups_required")
    views = tuple(tuple(group) for group in layers)
    if type(camera) is tuple and len(camera) == len(CAMERA):
        camera = dict(zip(CAMERA, camera, strict=True))
    _require(type(camera) is dict and set(camera) == set(CAMERA), "invalid_camera")
    cam = dict(camera)
    try:
        geometry.inputs(views, cam)
    except ValueError as exc:
        if str(exc) == "native_osc9_required":
            raise ValueError("readonly_vga_replay_layers_required") from None
        raise
    seen = set()
    for raw in views:
        marks = geometry.fingerprints(raw)
        _require(len(marks) == 16 and marks.isdisjoint(seen), "repeated_exposure")
        seen.update(marks)
        for frame in raw:
            support_profile.verify_support(frame["disp_q"], frame["conf"])
    return views, {k: float(cam[k]) for k in CAMERA}


def solve_optical(layers, camera, print_report):
    """Receive four ordered Context.run(...)[0] groups and inspect_prints output.

    camera is Context.cam or a tuple in CAMERA order. The first group is
    empty. Per-pose ok and candidate_common describe simulation geometry
    only. Formal accepted and common are always False and None respectively.
    """
    evidence = _print_evidence(print_report)
    views, cam = _inputs(layers, camera)
    # Reset OpenCV after print matching exactly as in the fixed-view solver.
    # Delegate its complete reference/pose/combine/independent_triad logic.
    # In particular a failed view can never be filled by an appearance link.
    geometry.cv2.setNumThreads(1)
    geometry.cv2.setRNGSeed(0)
    result = geometry.solve(views, cam)
    proposal = result["common"]
    _require((proposal is not None) == (result["reason"] == "ok")
             and len(result["poses"]) == 3 and result["accuracy_verified"] is False,
             "unexpected_geometry_result")
    if proposal is not None:
        _require(result["reference_ok"] is True and proposal["repeat_only"] is True
                 and all(p["ok"] is True for p in result["poses"]), "incomplete_candidate")
    # continuity.check is specified for native 1280x720 only. Do not resize
    # VGA, invent held LIVE frames or treat matching artwork as a substitute.
    continuity = dict(evaluated=False, status="unresolved", reason="native_hd_only",
                      requires_external_witness=True, identity_verified=False)
    # Whitelist numerical fields. Never forward the native intake's schema.
    output = dict(schema="osv8_optical_candidates_v1", offline=True, simulated=True,
                  development=True, depth_source="E98_STOCK_VERILATOR", hardware_depth=False,
                  board=False, station_verified=False, transport_verified=False,
                  metric_authorized=False, accuracy_verified=False, identity_verified=False,
                  identity_requires_operator=True, accepted=False, common=None,
                  reason="offline_candidate_only" if proposal is not None else result["reason"],
                  geometry_reason=result["reason"], reference_ok=result["reference_ok"],
                  poses=result["poses"], candidate_common=proposal,
                  print_evidence=evidence, continuity=continuity)
    for key in ("first_pass", "independent_rejection"):
        if key in result:
            output[key] = result[key]
    return output
