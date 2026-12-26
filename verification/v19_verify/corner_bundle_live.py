"""Conditional two-wall study, actual E99 exposures in RAM only.

This is an isolated diagnostic, never a dimension oracle or an FPS benchmark.
It never opens a replay, accepts reference sizes or saves pixels or corners.
"""
import argparse
from collections import Counter
from pathlib import Path
import time

from dev_roll import require, save
from dev_pixels import sha
from selection import current_trial, data
from prove_live import session, cloud_input
from light_repeat import Tap
from geometry_v11 import measure
from geometry_v11.quality import scoped_motion
from geometry_v11.v19 import acquire, flank
from geometry_v11.optics import native
from geometry_v11.studio import cadence
import corner_bundle_study as study
import base_hinge_study as hinge
import optical_hinge_study as optical
import vertex_end_study as vertices
import background_strip_study as exterior


def versions():
    return {p.name: sha(p) for p in (Path(__file__), *(Path(lib.__file__)
            for lib in (study, hinge, optical, vertices, exterior, acquire, flank, native, scoped_motion, cadence)))}


def metrics(trace):
    """Explicit allowlist of aggregate geometric observability checks."""
    out = {}
    for name in ("motion", "drift_px", "discrepancy", "seed_span_px", "joint_span_px",
                 "flat_gain_px"):
        if name in trace:
            out[name] = trace[name]
    for key in ("half_1", "half_2", "held_1", "held_2", "joint_1", "joint_2", "sensitivity"):
        if key in trace:
            out[key] = {k: v for k, v in trace[key].items() if k in (
                "angle_deg", "closure_px", "noise_deg", "tile_counts", "projection_rms_px",
                "free_angle_deg", "hinge_loo_px", "training_tiles", "fold_sensitivity_px",
                "angular_noise_deg", "base_epipolar_px", "base_d_error_px",
                "projection_max_px", "epipolar_px", "hinge_mismatch_px", "stress",
                "issues", "failure", "optical", "stops", "turn_sin", "conditional_hbt_mm",
                "outline_mm", "spatial_mm", "instrument_mm", "up_spread_deg")}
            if "exterior" in trace[key]:
                evidence = trace[key]["exterior"]
                public = out[key]["exterior"] = {"added": evidence.get("added", [])}
                for side in ("1", "2"):
                    public[side] = {k:v for k,v in evidence.get(side,{}).items() if k in (
                        "hidden","status","anchors","anchor_med_px","exterior_snr",
                        "valid_anchors","supporting_bands","exposed_strip_min_px","temporal_max_px")}
            if "vertices" in trace[key]:
                evidence = trace[key]["vertices"]
                steps = out[key]["ends"] = {"added": evidence.get("added", [])}
                for side in ("3", "4", "5", "6"):
                    if side not in evidence:
                        continue
                    e = evidence[side]
                    steps[side] = {k:v for k,v in e.items() if k in (
                        "status", "far_bands", "texture_advantage", "valid_q", "continues",
                        "epipolar_px", "d_error_px", "top_bottom_gap")}
                    for eye in ("L", "R"):
                        steps[side][eye] = e.get(eye, {}).get("status")
            for face in ("broad", "narrow"):
                if face in trace[key]:
                    out[key][face] = {k:v for k,v in trace[key][face].items() if k in (
                        "base_eyes", "individual_mm", "eye_gap", "mm_per_px")}
    return out


def measure_one(rows, geom, cam, rays, solver, **options):
    trace = {}
    start = time.perf_counter()
    shot = dict(first=int(rows[0]["frame_id"]), last=int(rows[-1]["frame_id"]))
    try:
        # Match the registered production start: authenticate both eyes,
        # then let the study check global motion, scoped ray masks and hull
        # overlap. The separate manual capture (frames8) requires the entire
        # background to be static and cannot be mixed with this experiment.
        raw, _ = acquire.verified(geom, rows)
        model = solver.solve(native.Evidence(raw), cam, raw, trace=trace, rays=rays, **options)
    except measure.NUMERIC as error:
        shot["reason"] = str(error)[:70]
    else:
        require(model["hidden_inferred"] and model["accuracy_verified"] is False
                and model["floor_observed"] is False and (
                    (solver is study and len(model["observed_corners_mm"]) == 6) or
                    (solver in (hinge, optical) and len(model["measured_base_ends_mm"]) == 2
                     and len(model["solved_hinge_mm"]) == len(model["conditional_top_ends_mm"]) == 2)),
                "observation class")
        hypothesis = model["rectangular_hypothesis"]
        shot.update(reason="conditional_only", hypothesis_mm=list(hypothesis["dims_mm"]))
    shot["global_still"] = trace["motion"] <= 1. if "motion" in trace else None
    shot.update(elapsed_ms=round(1000.*(time.perf_counter()-start),3), checks=metrics(trace))
    return shot


def exercise(proof, count):
    require(1 <= count <= 24 and native.connect(), "study requirements")
    current_trial(data(proof))
    binding, geom, grid = session(proof)
    require(geom.wire.epoch == 99 and cadence.speed(geom) == 42, "registered trial expected")
    tap = Tap()
    cam, rays = measure.camera(geom), scoped_motion.Rays(grid)
    version = versions()
    seen = set()
    records = []
    with cloud_input.live(geom, grid, reader="iocp", transport=binding["transport"],
                          on_frame=tap) as rx:
        tap.view = rx
        for _ in range(count):
            tap.arm()
            deadline = time.perf_counter()+9.
            while not tap.ready.wait(.02) and time.perf_counter() < deadline and not rx.closed:
                rx.drain()
            require(tap.ready.is_set() and not rx.closed, "no fresh eight-exposure window")
            frames = tap.take()
            require(all(f["frame_id"] not in seen for f in frames), "overlapping captures")
            seen.update(f["frame_id"] for f in frames)
            row = measure_one(frames, geom, cam, rays, study)
            row["base"] = measure_one(frames, geom, cam, rays, hinge)
            row["optical"] = measure_one(frames, geom, cam, rays, optical)
            row["vertex"] = measure_one(frames, geom, cam, rays, optical, vertices=True)
            row["exterior"] = measure_one(frames, geom, cam, rays, optical, background=True)
            require(all(row[k] == row[branch][k] for branch in ("base", "optical", "vertex", "exterior")
                        for k in ("first", "last")),
                    "unpaired trial")
            records.append(row)
            del frames
            rx.drain()
            print(row["first"], row["reason"], row["base"]["reason"], row["optical"]["reason"], row["vertex"]["reason"], flush=True)
    current_trial(data(proof))
    require(version == versions() and len(seen) == count*8, "source drift or incomplete burst")
    outcomes = dict(fold=dict(Counter(r["reason"] for r in records)),
                    base=dict(Counter(r["base"]["reason"] for r in records)),
                    optical=dict(Counter(r["optical"]["reason"] for r in records)),
                    vertex=dict(Counter(r["vertex"]["reason"] for r in records)),
                    exterior=dict(Counter(r["exterior"]["reason"] for r in records)))
    print("Independent, conditional research output only", outcomes)
    save("live_fold",dict(proof=proof, receiver=binding["receive_proof"],
                           sources=version, numeric_only=True, metric_accuracy=False,
                           qualifies_rate=False, outputs=outcomes, stream_resets=tap.breaks,
                           session_records=records))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("proof")
    parser.add_argument("--count", type=int, default=4)
    args = parser.parse_args()
    exercise(args.proof, args.count)
