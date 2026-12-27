"""Compare short-horizon and two-turn plans on frozen coordinates only."""
import argparse
from collections import Counter
from pathlib import Path
import sys
from time import perf_counter
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"vantage"))
import survey


def run(roll):
    rows = list(survey.records(roll))
    from geometry_v11 import measure
    from geometry_v11.panels import need
    from geometry_v11.optics.projective import Pose
    from geometry_v11.quality.replicate import Measurement
    from geometry_v11.v20 import tour
    from geometry_v11.v20 import multiview as mv

    need(len(rows) == {"e97":27,"hd":21}[roll], "wrong_denominator")
    count, elapsed, margins, widths = Counter(), [], [], []
    for model, cam in rows:
        if not model or "dims" not in model:
            count["no_pose"] += 1
            continue
        need(model["accuracy_verified"] is False, "invalid_input")
        corners = model["corners"]
        checked = measure.geometry(model["dims"], corners, cam, model["xyz"])
        for key in ("rig_range_mm","volume_cm3","dims","corners","xyz"):
            need(np.allclose(model[key],checked[key]), "changed_geometry")
        pose = Pose.read(corners,cam)
        order = [1,2,0] if pose.side[1]>=pose.side[2] else [2,1,0]
        d = pose.center - [cam["baseline_mm"]*.5,0.,0.]
        facing = abs(pose.axes[order]@d)/np.linalg.norm(d)
        previous = [Measurement(tuple(model["dims"]),tuple(facing),np.linalg.norm(d))]
        old = mv.plan(corners,cam,previous)
        start = perf_counter()
        new = tour.plan(corners,cam,previous)
        elapsed.append(1000.*(perf_counter()-start))
        count["pose"] += 1
        arc = tour.Arc(corners,cam,previous)
        w, sep, routes = arc.routes()
        future = routes.min(1)
        aggressive = tour._recommend(arc,prefer_corridor=True)
        if aggressive and aggressive["aim_deg"]:
            need(new and not new["future_opening"], "unexpected_control")
            def at(cue):
                angle = cue["angle_deg"]*(1 if cue["away"]=="right" else -1)
                return w[tour.COMMANDS.tolist().index(angle)]
            count["control_aim_only"] += 1
            widths.append((at(new),at(aggressive)))
        pair, fallback = [], []
        for name, choice in (("old",old),("new",new)):
            immediate = complete = False
            if choice:
                need(choice["simulated"] and choice["accuracy_verified"] is False, "release")
                angle = choice["angle_deg"]*(1 if choice["away"]=="right" else -1)
                i = tour.COMMANDS.tolist().index(angle)
                immediate = w[i]>0
                complete = future[i]>0
                count[name+"_cues"] += 1
                count[name+"_supported"] += int(immediate)
                count[name+"_two_steps"] += int(complete)
                if choice["future_opening"]:
                    count[name+"_expects_third"] += 1
                    count[name+"_unconfirmed_third"] += int(not complete)
                if name == "new":
                    need(choice["future_opening"]==bool(complete) and immediate
                         and choice["min_face_px"]==int(w[i]) and choice["support_checked"]
                         and choice["separation_deg"]==int(sep[i]), "wrong_cue")
                    if choice["aim_deg"]:
                        need(not complete and choice["third_min_face_px"] is None, "partial_is_not_full")
                        count["aim_only"] += 1
                    if not complete:
                        need(w[i] >= w.max()-1.e-7, "unnecessary_aperture_loss")
                fallback.append(w[i])
                pair.append(min(w[i],future[i]))
            else:
                pair.append(0.)
                fallback.append(0.)
        if min(pair)>0:
            count["common_pairs"] += 1
            margins.append(pair)
            need(pair[1]>=pair[0]-1.e-7, "lost_pair_margin")
        elif min(fallback)>0 and max(pair)==0:
            need(fallback[1]>=fallback[0]-1.e-7, "lost_width")
        count["pair_gain"] += int(pair[1]>0 and pair[0]==0)
        count["pair_loss"] += int(pair[0]>0 and pair[1]==0)
        count["first_loss"] += int(fallback[0]>0 and fallback[1]==0)
    print(roll,dict(count))
    if widths:
        print("partial_width_px_min_median_widest_aim",
              np.round(np.percentile(widths,[0,50],axis=0),3).tolist())
    if margins:
        print("common_tightest_px_min_median_old_new",
              np.round(np.percentile(margins,[0,50],axis=0),3).tolist())
    print("full_planner_ms_p50_p95", np.round(np.percentile(elapsed,[50,95]),3).tolist())


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("roll", choices=("e97","hd"))
    run(ap.parse_args().roll)
