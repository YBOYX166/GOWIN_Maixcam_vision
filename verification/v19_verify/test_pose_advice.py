"""Test commands with independent pinhole rendering and actual Series receipts."""
import json
import dev_roll as d
from dev_roll import np, require, cv2
from geometry_v11.optics.projective import Pose
from geometry_v11.studio import repeated
from geometry_v11.quality import pose_advice as plan
from test_repeat_projection import CAM, pose, report
from pose_advice_check import visible, turn
from duel_repeat import readout
from geometry_v11 import measure


def check():
    count, absent = 0, 0
    for tilt in (0.,18.,34.):
        for yaw in (-66,-40,-12,0,27,44,80):
            for x in (-120.,0.,120.):
                for z in (650.,1150.,2200.):
                    p=Pose.read(pose(yaw,x=x,z=z),CAM)
                    p.axes=p.axes@cv2.Rodrigues(np.array([-np.deg2rad(tilt),0.,0.]))[0].T
                    try:
                        ref=measure.geometry([300.,150.,180.],p.points(),CAM)
                    except ValueError:
                        continue
                    prev=[readout(ref,CAM)]
                    answer=plan.suggest(p.points(),CAM,prev)
                    flipped=plan.suggest(p.points()[[0,1,4,5,2,3,6,7]],CAM,prev)
                    require(answer==flipped,"depends on vertex permutation")
                    if answer is None:
                        absent+=1
                        continue
                    step=answer["angle_deg"]*(1 if answer["away"]=="right" else -1)
                    ok,span,gap=visible(p,step,prev)
                    require(ok=="ok" and span>=answer["min_face_px"]-1.e-6 and
                            gap>=answer["separation_deg"]-1.e-6, "unsafe turn")
                    count+=1
    require(count>20 and absent>0, "missing coverage")
    for bad in (pose(x=-800.),pose()*np.nan,pose(z=100.)):
        require(plan.suggest(bad,CAM,prev) is None,"offscreen command")
    print("PASS independent projection, all four face sides, 0.25-degree scan",count,
          "valid commands",absent,"explicit abstentions")


def series():
    p=Pose.read(pose(),CAM)
    state=None
    for i in range(1,4):
        body=report(i,p.points(),True)
        state,receipt=repeated.Series.add(state,state.token if state else "start",body,1,i)
        encoded=json.loads(json.dumps(receipt,allow_nan=False))
        require("corners" not in encoded and not receipt["accuracy_verified"],"privacy")
        if i<3:
            turn_order=receipt["next_view"]
            require(turn_order and not turn_order["accuracy_verified"] and turn_order["simulated"]
                    and "summary" not in encoded,"invalid flag")
            step=turn_order["angle_deg"]*(1 if turn_order["away"]=="right" else -1)
            p=turn(p,step)
        else:
            require(state is None and receipt["summary"]["ok"] and "next_view" not in receipt
                    and receipt["summary"]["projection"]["compatible"],"stale suggestion")
    _,old=repeated.Series.add(None,"start",report(1,pose(),False),1,0.)
    require("next_view" not in old,"legacy suggestion")
    print("PASS two commands to a compatible summary, no stale or legacy cue")


if __name__=="__main__":
    check()
    series()
