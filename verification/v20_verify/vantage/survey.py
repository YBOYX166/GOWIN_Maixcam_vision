"""Aggregate retake advice on sealed development coordinates. No image reads."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

HERE = Path(__file__).resolve().parent


def records(roll):
    # Load the existing read-only verifiers in separate processes. They
    # identify different, deliberately incompatible input families.
    if roll == "e97":
        sys.path.insert(0, str(HERE.parent/"triad"))
        from triangulate import PREVIOUS, info, ungraded, d
        d.require(ungraded(), "labels_loaded")
        models, graph, cam = info.previous(*PREVIOUS)
        d.require(len(models)==27 and graph.keys()==models.keys(), "incomplete")
        for model in models.values():
            yield model, cam
        d.require(ungraded(), "unexpected_grader")
    else:
        sys.path.insert(0, str(HERE.parent/"continuity"))
        from native_limits import bindings, priors, isolated
        isolated()
        for _, cam, models in priors(bindings()).values():
            for model in models:
                yield model, cam
        isolated()


def probe(roll):
    rows = list(records(roll))
    from geometry_v11 import measure
    from geometry_v11.optics.projective import Pose
    from geometry_v11.v20 import vantage
    from geometry_v11.panels import need
    need(len(rows) == {"e97":27,"hd":21}[roll], "wrong_denominator")
    counts = Counter()
    times, changes, after = [], [], []
    for model, cam in rows:
        if not model or "dims" not in model:
            counts["no_pose"] += 1
            continue
        # The archive supplies coordinates, not a measurement-release method.
        # Do not fabricate a 'walls' or 'top' claim to use the live entry.
        need(model["accuracy_verified"] is False, "invalid_input")
        checked = measure.geometry(model["dims"], model["corners"], cam, model["xyz"])
        for field in ("rig_range_mm","volume_cm3","dims","corners","xyz"):
            need(np.allclose(model[field], checked[field]), "changed_geometry")
        p = Pose.read(model["corners"], cam)
        axis = [1,2,0] if p.side[1]>=p.side[2] else [2,1,0]
        d = p.center - [.5*cam["baseline_mm"], 0., 0.]
        view = abs(p.axes[axis]@d)/np.linalg.norm(d)
        probe = vantage.replicate.Measurement(tuple(checked["dims"]), tuple(view), np.linalg.norm(d))
        start = perf_counter()
        info = vantage._forecast(checked, cam, probe)
        times.append(1000.*(perf_counter()-start))
        need(info["diagnostic_only"] and not any(info[k] for k in
              ("accepted", "metric_authorized", "accuracy_verified")), "released")
        counts[info["reason"]] += 1
        if info["cue"]:
            cue = info["cue"]
            need(info["reason"]=="retry_turn" and
                 not all(v["sufficient"] for v in info["current"])
                 and cue["min_extent"]>=.25 and cue["min_count"]>=4, "impossible_hint")
            changes.append(cue["angle_deg"])
            after.append(cue["min_extent"])
    print(roll, len(rows), dict(counts))
    if changes:
        print("angle_range_deg", min(changes), max(changes),
              "worst_predicted_extent", round(min(after),4))
    print("planner_ms_p50_p95",np.round(np.percentile(times, [50,95]), 3).tolist())


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("roll", choices=("e97","hd"))
    probe(ap.parse_args().roll)
