"""Post-measurement audit of h, r, contact, orientation and scale. No new labels."""
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import math
import re

import dev_roll as d
import joint_score as joint
import studio_archive as archive
import refcheck_floor as aux
from refcheck_select import SOURCE, SCORES, identity
from shape_bound import previous

np = d.np


def board(cam):
    """A4 is a separate scale check. Never substitute it for the iPad fit."""
    wire, bound, _, fit = archive.station()
    _, calibration = archive.field.manifest()
    d.require(bound == cam and calibration["fit_sha256"] == fit and wire.epoch == 97,
              "wrong recorded geometry")
    d.require(calibration["size"] == [640, 480] and calibration["square_mm"] == 18. and
              abs(cam["fx"]-calibration["fx"]) < 1.e-6 and
              abs(cam["baseline_mm"]-calibration["baseline_mm"]) < 1.e-6,
              "unrelated calibration")
    rows, frames, seals = [], set(), []
    for p in sorted(archive.local(archive.session(archive.EARLY)/"alignment").glob("*.json")):
        item = archive.get(archive.local(p))
        d.require(item["fit"] == fit and item["wire"] == wire.calib_id and
                  item["declared_pitch_mm"] == 24, "wrong checkerboard")
        seals.append(archive.sha(p))
        for check in item["rows"]:
            d.require(check["status"] == check["hardware"]["status"] == "OK"
                      and check["frame"] not in frames, "duplicate or failed board")
            frames.add(check["frame"])
            rows.append(check)
    d.require(len(rows) == 20, "changed alignment evidence")
    summary = {}
    fb = cam["fx"]*cam["baseline_mm"]
    for region in ("left", "center", "right"):
        keep = [r for r in rows if r["region"] == region]
        values = {}
        for branch in ("raw", "hardware"):
            arr = [z[branch] for z in keep]
            cols = ("pitch_x_mm", "pitch_y_mm", "dy_median_px", "dy_p95_px", "median_z_mm")
            stats = {key: float(np.median([r[key] for r in arr])) for key in cols}
            stats["scale_hypothesis"] = float(np.median([24./r["pitch_x_mm"] for r in arr]))
            stats["shift_hypothesis_px"] = float(np.median([
                (r["pitch_x_mm"]/24.-1.)*fb/r["median_z_mm"] for r in arr]))
            values[branch] = stats
        summary[region] = dict(n=len(keep), **values)
    medians = [r["hardware"] for r in summary.values()]
    return dict(epoch=wire.epoch, camera=cam, fit=fit, declared_mm=24., sources=seals,
                calibration={k:calibration[k] for k in
                    ("square_mm", "size", "baseline_mm", "fx", "rms", "p95_vertical_px")},
                checks=summary, n=len(rows),
                area_balanced_scale=np.median([r["scale_hypothesis"] for r in medians]),
                area_balanced_shift_px=np.median([r["shift_hypothesis_px"] for r in medians]),
                worst_map_p95_px=float(np.max([v["map_p95_px"] for v in rows])))


def decompose(vertical, radial, h, r, measured_height, fitted_h, axial_height, contact):
    """Exact additive split of R_model - R_label, not a causal attribution."""
    label_v = h-.5*measured_height
    total = math.hypot(radial, vertical)+math.hypot(r, label_v)
    slope = (vertical+label_v)/total
    parts = dict(ground_radius=(radial**2-r**2)/total, camera_height=slope*(fitted_h-h),
                 contact=-slope*contact, object_height=-.5*slope*(axial_height-measured_height))
    error = math.hypot(radial, vertical)-math.hypot(r, label_v)
    d.require(abs(sum(parts.values())-error) < 1.e-6, "range split invalid")
    return dict(error_mm=error, components_mm=parts)


def record(cam, model, plane, label, scored, checks):
    l, w, height = (float(label[k+"_mm"]) for k in "LWH")
    h, r = float(label["camera_height_mm"]), float(label["ground_center_mm"])
    expected = math.hypot(r, h-.5*height)
    z = float(label["dist_true_mm"])
    truth = [l, w, height, l*w*height/1000., z]
    d.require(abs(expected-z) <= .000501 and np.allclose(truth, scored["truth"], atol=1.e-8, rtol=0.),
              "mismatched ruler or units")
    rig = np.array([.5*cam["baseline_mm"], 0., 0.])
    n = np.asarray(plane["original"]["normal"])
    left_h = plane["original"]["h_left_mm"]
    fitted_h = left_h+rig@n
    c = np.array(model["xyz"])
    pts = np.array(model["corners"])
    axial_height = (pts[1]-pts[0])@n
    contact = pts[::2].mean(0)@n+left_h
    radial = np.linalg.norm(aux.projected(c, n, rig))
    vertical = -(c-rig)@n
    parts = decompose(vertical, radial, h, r, height, fitted_h, axial_height, contact)
    d.require(abs(parts["error_mm"]+expected-model["rig_range_mm"]) < 1.e-6, "range mismatch")
    original = aux.perimeter(pts, n, rig)
    original.update(projected_center_mm=radial, vertical_mm=vertical, gap_mm=contact,
                    h_rig_mm=fitted_h, pitch_deg=plane["original"]["pitch_deg"])
    independent = plane["body"]
    # Projection counterfactuals preserve the observed azimuth and the
    # tape's own h/r. They never enter any pose or image reconstruction.
    f = np.array([cam["fx"],cam["fy"]])
    p = pts[::2].mean(0)
    direction = aux.projected(p, n, rig)
    direction /= np.linalg.norm(direction)
    marker = rig-h*n+r*direction
    pixel_gap = f*(marker[:2]/marker[2]-p[:2]/p[2])
    estimated = float(model["rig_range_mm"])
    needed_height = .5*height+math.sqrt(max(0., estimated**2-r**2))
    needed_radial = math.sqrt(max(0., estimated**2-(h-.5*height)**2))
    # A single lens plumb can change r by no more than half the baseline.
    lens_limit = .5*cam["baseline_mm"]
    bound = math.hypot(r+lens_limit, h-.5*height)
    native = cam["fx"]*cam["baseline_mm"]/c[2]
    shift = checks["area_balanced_shift_px"]
    resized = native/(native+shift)
    info = dict(tier=int(label["dist_tier_mm"]), ruler_h_mm=h, ruler_r_mm=r, entry_H_mm=height,
                pose_note=float(label["yaw_deg_note"]), pitch_note=float(label["pitch_deg"])
                if label["pitch_deg"] else None, correction=bool(label["correction_sha256"]),
                rounding_mm=z-expected, original=original, original_signed_pct=scored["signed_pct"],
                formula_mm=expected, range_mm=estimated, optical_z_mm=float(c[2]),
                required_h_if_r_fixed_mm=needed_height, required_r_if_h_fixed_mm=needed_radial,
                max_single_lens_R_mm=bound, base_marker_delta_px=pixel_gap,
                independent=independent, measured_floor=plane["h_rig_mm"],
                independent_pitch_deg=plane["pitch_deg"], split_height_mm=plane["split_height_mm"],
                split_angle_deg=plane["split_angle_deg"], prior_angle_deg=plane["original_angle_deg"],
                alternative_cross_axis_mm=min(abs(model["dims"][2]-l), abs(model["dims"][2]-w)),
                vertical_residual_mm=float(model["dims"][2]-height),
                scale_hypothesis_pct=100.*(checks["area_balanced_scale"]-1.),
                shift_hypothesis_pct=100.*(resized-1.), **parts)
    # Raw hand-entered fields are retained only in the local score receipt.
    return info


def main(name):
    d.require(re.fullmatch(r"refcheck_measure_\d{8}_\d{6}_\d{6}\.json", name), "wrong observation")
    info = d.read(name)
    select = d.read(info["selection"])
    d.require(info["type"] == "refcheck_measure" and info["roster_sha"] == identity(info["selection"])
              and info["prediction"] == select["prediction"] == identity(SOURCE)
              and select["scores"] == identity(SCORES) and info["development_only"] and
              all(info[k] is False for k in ("labels", "images", "blind", "hardware", "deployable")),
              "unverified measurement")
    p, scores = previous(SOURCE, SCORES)
    old, early, gauges, _, empty, proof = joint.sealed(joint.history.JOINT_PRED, archived_e97=True)
    keys = {rec["sensor_sha256"]:key for key, rec in old.items()}
    cam = info["camera"]
    checks = board(cam)
    results, references = [], []
    for row in scores["rows"]:
        if row["role"] == "earlier":
            continue
        token = row["source"]
        key = keys[token]
        obs = info["rows"][token]
        d.require(select["selection"][token] == row["role"] and key not in early, "mixed split")
        if row["role"] == "empty":
            d.require(key in empty and "body" not in obs, "not empty")
            references.append([obs["h_rig_mm"], obs["pitch_deg"], obs["split_height_mm"]])
            continue
        entry = record(cam, p["rows"][token]["refine"], obs, gauges[key], row["refine"], checks)
        alignment = obs["alignment"]
        if alignment["valid"]:
            empty_plane = info["rows"][alignment["reference"]]
            d.require(select["selection"][alignment["reference"]] == "empty", "nonempty matched")
            entry["background"] = dict(shifts=[v["offset_px"] for v in alignment["eyes"]],
                                      consistency=[v["median_residual_px"] for v in alignment["eyes"]],
                                      height_diff_mm=obs["h_rig_mm"]-empty_plane["h_rig_mm"],
                                      angle_deg=aux.angle(obs["normal"], empty_plane["normal"]))
        results.append(entry)
    d.require(len(results) == 10 and len(references) == 6, "not the complete audit")
    print("range tiers", dict(Counter(item["tier"] for item in results)))
    print("balanced board scale and zero point", checks["area_balanced_scale"], checks["area_balanced_shift_px"])
    print("largest h/r conversion residual mm", max(abs(r["rounding_mm"]) for r in results))
    for r in results:
        if r["tier"] == 500:
            print("near err, r part, h part, contact, height, pixel displacement",
                  np.round([r["error_mm"], *r["components_mm"].values(), *r["base_marker_delta_px"]], 2))
    d.save("refcheck_score", dict(type="post_seal_reference_audit", prediction=identity(SOURCE),
           scores=identity(SCORES), measurement=identity(name), source=sha256(Path(__file__).read_bytes()).hexdigest(),
           gauge_seal=proof["joint_sha"], references=references, alignment=checks, results=results,
           development_only=True, hardware=False, blind=False, deployable=False, new_labels=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("name")
    main(**vars(cli.parse_args()))
