"""Same pinned two-loss walk with a non-authoritative, current surface layer."""
from collections import Counter
import json
from pathlib import Path
import sys
from time import perf_counter

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"analytic_walk"))
from rejoin import run, require
from motion_rig import np
from geometry_v11.v20.live_relief.temporal import Live


class Watch:
    def __init__(self):
        self.live=Live()
        self.count={}
        self.owners={}
        self.cost=[]
        self.states=Counter()

    def __call__(self,engine,state,image):
        start=perf_counter()
        result=self.live.view(engine,state,image)
        self.cost.append(1000*(perf_counter()-start))
        if result is None:
            return
        need=result.spatial
        require(result.seq==image.seq and result.epoch==engine.epoch
                and not state.single and not state.joint and result.first+2<=result.seq
                and need["visible_only"] and not need["metric_authorized"],"bad_overlay")
        xy=need["pixels"]
        x,y=xy.T
        require(len(x)>=12 and image.trusted[y,x].all()
                and np.all(np.abs(image.q[y,x].astype(int)-need["q6"])<.32*64)
                and "dims" not in need, "uncertified_ray")
        self.count[image.seq]=len(x)
        self.owners[image.seq]=result.first
        self.states[(engine.epoch,result.first)]+=1


def grade(w,out,rows,times):
    require(out["rounds"][2]["plan"]==
            "721789a89140ba8f2e08a815e0c5c2244f5c9c4fa66d1fd022a80fea0b9c72ba","changed_solver")
    for i,r in enumerate(out["rounds"]):
        valid_stops=list(zip(r["requests"],r["retired"],strict=True))
        for n in w.count:
            if rows[n].epoch==i+1:
                require(any(a==w.owners[n] and a+2<=n<(b or r["last"]+1)
                            for a,b in valid_stops),"past_retired")
    delays=[]
    for k in out["losses"]:
        first=k["revoked"]
        require(not any(first<=j<k["restart"]+10 for j in w.count),"too_early")
        future=next((n for n in w.count if rows[n].epoch==k["epoch"]+1),None)
        delays.append((future,round(1000*(times[future]-times[first]),2) if future else None))
    require(not set(w.count).intersection(range(out["exposures"]-13,out["exposures"]+1)),
            "phantom_patch")
    return dict(diagnostic_only=True,authority=False,
                frames=len(w.count),vertices=int(np.median(list(w.count.values()))) if w.count else 0,
                counts_by_request={v:w.states[(r["epoch"],v)] for r in out["rounds"] for v in r["requests"]},
                recovery=delays,p95_ms=round(float(np.percentile(w.cost,95)),3),
                max_ms=round(max(w.cost),3))


if __name__=="__main__":
    monitor=Watch()
    result=grade(monitor,*run(observer=monitor))
    print(json.dumps(result,allow_nan=False))
    require(all(d[0] is not None for d in result["recovery"]), "missing_preview")
