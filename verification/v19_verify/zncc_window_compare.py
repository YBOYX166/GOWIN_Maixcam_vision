"""Characterize the finite 11x11 support on 27 immutable E97 development bursts.

An estimator receives only packed sensor samples and six calibration values.
The 8-frame optical admission is shared, so these are *conditional* residuals.
The folds in a plane are correlated. No prediction, decision, or test-exposure
measurement here can change a box, authorize display, or enter its confidence.
"""
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter
import sys

import dev_roll as d
import precision_benchmark as control
import zncc_window_model as optical
from geometry_v11 import measure
from geometry_v11.optics import native
from geometry_v11.v19 import acquire

np = d.np
STRATA = ("floor", "axis0", "axis1", "axis2")
CONTROL = ("center", "gradient", "window")
DIRECTIONS = (*CONTROL, "reverse", "phase", "phase_window")
BANNED = ("grade", "joint_score", "finite_score")


def sources():
    snapshot = d.version(Path(__file__).resolve(), Path(optical.__file__).resolve())
    for key, digest in control.source().items():
        d.require(key not in snapshot or snapshot[key] == digest, "concurrent edit")
        snapshot[key] = digest
    return snapshot


def orientation(fits):
    """Signed changes are not accuracy. Compare normals only in the same hemisphere."""
    result = {}
    base = fits["center"]
    if base is None:
        return result
    for key in CONTROL[1:]:
        other = fits[key]
        if other is None:
            continue
        a = np.asarray(base["normal"])
        b = np.asarray(other["normal"])
        cos = float(a @ b)
        if cos > 0.:
            result[key] = dict(angle_deg=float(np.rad2deg(np.arctan2(np.linalg.norm(np.cross(a, b)), cos))),
                               delta_h_mm=other["h_mm"]-base["h_mm"])
    return result


def observe(frames, cam):
    d.require(len(frames) == 8 and all(not f.flags.writeable for f in frames)
              and set(cam) == {"fx","fy","cx","cy","d_cx","baseline_mm"}, "unexpected estimator input")
    trace = {}
    # A refused observation does not become an "empty scene". Ground-only
    # diagnostics stay separate from fitted-cuboid results in the report.
    try:
        seed = acquire.cold(frames, dict(cam), trace=trace, uprights=True)
        verified = acquire.reviewed(seed, frames, "refine")
    except measure.NUMERIC as exc:
        entry = dict(status="refused", reason=str(exc)[:72], floor=bool(trace.get("floor_observed")))
        if (not entry["floor"] or "zones" in trace or trace.get("motion", 2.) > 1.
                or "floor" not in trace):
            return entry
        plane = trace["floor"]
        chart = native.Chart((plane["normal"], plane["height_mm"]), cam)
        subject = None
    else:
        entry = dict(status="admitted", review=trace.get("review"),
                     floor=bool(trace.get("floor_observed")))
        subject = verified.proposal["corners"]
        chart = verified.chart if entry["floor"] else None
    result = optical.study(frames, dict(cam), chart=chart, corners=subject)
    d.require(result["schema"] == "zncc-window-1" and result["diagnostic_only"] is True
              and result["excludes_hull"] is (subject is not None), "model scope")
    for name, plane in result["planes"].items():
        d.require(name == plane["name"] and name in STRATA and
                  (entry["status"] == "admitted" or name == "floor"), "unknown surface")
        plane["sensitivity"] = orientation(plane["fits"])
    entry["diagnosis"] = result
    return entry


def pairs(plane):
    """Use only complete common four-fold comparisons, never best fold(s)."""
    rows = plane["validation"]
    if plane["status"] not in ("consistent", "not_supported", "one_sided_or_subcode"):
        return None
    if (len(rows) != 4 or any(r["status"] not in
            ("consistent", "not_supported", "one_sided_or_subcode") for r in rows)):
        return None
    d.require({(r["train_half"], r["train_parity"]) for r in rows} ==
              {(0,0), (1,0), (0,1), (1,1)}, "duplicate partitions")
    for row in rows:
        d.require(row["common"] == row["test_rows"] and row["common"] > 0 and
                  row["training_window_cells"] == row["train_rows"] and
                  row["train_half"]+row["test_half"] == 1 and
                  row["train_parity"]+row["test_parity"] == 1, "unequal footprints")
    cells = sum(r["common"] for r in rows)
    output = {}
    for part, methods in (("forward", DIRECTIONS), ("refit", CONTROL)):
        for method in methods:
            errors = [r[part][method]["mae_px"] for r in rows]
            d.require(np.isfinite(errors).all() and min(errors) >= 0, "invalid error")
            output[part+"_"+method] = float(sum(r["common"]*e for r, e in zip(rows, errors))/cells)
    return output


def gradients(plane):
    """Gradient-only alternative. Neither condition on nor replace window tests."""
    rows = plane["validation"]
    if plane["status"] == "sensor_mismatch" or len(rows) != 4 or any(
            a.get("gradient_pair", {}).get("status") != "available" for a in rows):
        return None
    d.require({(r["train_half"],r["train_parity"]) for r in rows} ==
              {(0,0),(1,0),(0,1),(1,1)}, "incomplete gradient partitions")
    output = {}
    count = sum(a["test_rows"] for a in rows)
    for a in rows:
        d.require(a["test_rows"] == a["gradient_pair"]["common"] > 0 and
                  a["train_half"]+a["test_half"] == 1 and a["train_parity"]+a["test_parity"] == 1,
                  "gradient overlap")
    for key in ("center", "gradient", "reverse", "refit"):
        e = [a["gradient_pair"][key]["mae_px"] for a in rows]
        d.require(np.isfinite(e).all() and min(e) >= 0,"invalid gradient error")
        output[key] = float(sum(a["test_rows"]*v for a,v in zip(rows,e))/count)
    return output


def summarize(records):
    counts, report = Counter(), {}
    for story in records:
        counts[story["status"]] += 1
    planes = defaultdict(list)
    for story in records:
        for name, item in story.get("diagnosis", {}).get("planes", {}).items():
            key = name if story["status"] == "admitted" else "no_box_floor"
            planes[key].append(item)
    for key, items in planes.items():
        matched = [r for r in map(pairs, items) if r is not None]
        block = dict(offered=len(items), complete=len(matched),
                     sites=sum(a["sites"] for a in items), rows=sum(a["rows"] for a in items),
                     reproduced=sum(a["exposures"] for a in items),
                     statuses=Counter(a["status"] for a in items),
                     rejected=sum((Counter(a["rejections"]) for a in items), Counter()))
        linear = [g for g in map(gradients, items) if g is not None]
        block["gradient_complete"] = len(linear)
        if linear:
            block["gradient_mae_px"] = {k:float(np.mean([g[k] for g in linear])) for k in linear[0]}
            block["gradient_better"] = sum(g["refit"] < g["center"] for g in linear)
        if matched:
            # One vote per plane per burst, not per pixel.
            gains = [r["refit_center"]-r["refit_window"] for r in matched]
            block["mean_mae_px"] = {k:float(np.mean([r[k] for r in matched])) for k in matched[0]}
            block["improved_planes"] = sum(x > 0. for x in gains)
            block["paired_gain_px"] = dict(median=float(np.median(gains)),
                                             worst=float(min(gains)), best=float(max(gains)))
        report[key] = block
    return dict(bursts=counts, planes=report)


def main():
    frozen = sources()
    d.require(not set(BANNED).intersection(sys.modules) and native.connect(), "uncontrolled environment")
    rows = {}
    for token, frames, cam in control.samples():
        t = perf_counter()
        d.require(token not in rows, "duplicate")
        rows[token] = observe(frames, cam)
        rows[token]["elapsed_ms"] = (perf_counter()-t)*1000.
    d.require(len(rows) == 27 and frozen == sources() and not set(BANNED).intersection(sys.modules),
              "mixed experiment")
    summary = summarize(list(rows.values()))
    print(summary["bursts"])
    for k, p in summary["planes"].items():
        print(k, p["statuses"], "paired", p["complete"], "gain", p.get("paired_gain_px"))
    d.save("zncc_window", dict(type="window11_development", development_only=True, board=False,
           diagnostic_only=True, blind=False, accuracy_verified=False, source=frozen,
           summary=summary, rows=rows))


if __name__ == "__main__":
    main()
