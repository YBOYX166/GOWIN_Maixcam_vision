"""Ask the original three-stop planner to check each predicted first angle.

Reuses sealed, unlabelled corner records only. Nothing is written to disk.
"""
from collections import Counter
from pathlib import Path
from time import perf_counter
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"vantage"))
import survey


def run(roll):
    rows = list(survey.records(roll))
    from geometry_v11 import measure
    from geometry_v11.panels import need
    from geometry_v11.optics.projective import Pose
    from geometry_v11.quality import pose_advice as q, replicate
    from geometry_v11.v20 import aimed, first_view
    import numpy as np

    def shape(corners, cam):
        p = Pose.read(corners, cam)
        order = [1,2,0] if p.side[1]>=p.side[2] else [2,1,0]
        sight = p.center - [.5*cam["baseline_mm"],0.,0.]
        length = np.linalg.norm(sight)
        return replicate.Measurement(tuple(p.side[order]), tuple(abs(p.axes[order]@sight)/length), length)

    result, times = Counter(), []
    need(len(rows)=={"e97":27,"hd":21}[roll],"wrong_source")
    for model, cam in rows:
        if not model or "dims" not in model:
            result["absent"] += 1
            continue
        points = model["corners"]
        p = Pose.read(points, cam)
        checked = measure.geometry(model["dims"], points, cam, model["xyz"])
        need(model["accuracy_verified"] is False and all(
            np.allclose(model[k],checked[k]) for k in ("volume_cm3","rig_range_mm","xyz","dims","corners")),
            "changed_geometry")
        origin = shape(points, cam)
        result["present"] += 1
        try:
            aimed.check_view(points, cam, origin)
        except ValueError as exc:
            why = str(exc)
            need(why in ("aim_outside","aim_two_walls","aim_support"), "malformed")
        else:
            if aimed.plan(points, cam, [origin]) is not None:
                result["already"] += 1
                continue
            why = "aim_no_route"
        before = perf_counter()
        cue = first_view.suggest(points, cam, origin)
        times.append(1000.*(perf_counter()-before))
        result["failed_"+why] += 1
        if not cue:
            result["no_advice"] += 1
            continue
        result["advised_"+why] += 1
        result["tol_"+str(cue["tolerance_deg"])] += 1
        path = p.center+q.turn(p.points()-p.center, p.axes[0])
        signed = cue["angle_deg"]*(1 if cue["away"]=="right" else -1)
        radius = int(cue["tolerance_deg"]/q.STEP)
        safe,sign,*_ = q.sweep(points, cam, [origin])
        lo,hi = cue["stop_deg"]
        for index in q.LIMIT+int(signed/q.STEP)+np.arange(-radius,radius+1):
            next_pose = path[index]
            new = shape(next_pose, cam)
            aimed.check_view(next_pose, cam, new)
            angle = aimed.delta(points, next_pose, cam)
            need(safe[index] and sign[index] and abs(angle-signed)<=cue["tolerance_deg"]+aimed.EPS
                 and lo-aimed.EPS<=aimed.mv.bearing(new)<=hi+aimed.EPS, "bad_turn")
            target = aimed.plan(next_pose, cam, [new])
            need(target is not None and target.final_px>=q.MIN_SPAN, "cannot_finish")
            result["verified_landings"] += 1
        result["advised"] += 1
    need(result["present"]==result["already"]+result["advised"]+result["no_advice"], "lost_case")
    print(roll, dict(result))
    if times:
        print("advice ms (p50 p95)",np.round(np.percentile(times,[50,95]),2).tolist())


if __name__=="__main__":
    run(sys.argv[1])
