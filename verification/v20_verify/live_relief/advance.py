"""Optional full synthetic recovery test from an assembled LIVE payload.

Run only when RAM allows. pending_surface is an observational diagnostic.
No networking, hardware timing, display, or measuring authority.
"""
from time import perf_counter
import json

from replay import Watch,grade,run,require,np
from geometry_v11.v20.live_relief.pending import Pending


class During(Watch):
    def __init__(self):
        super().__init__()
        self.layers=Pending()
        self.stage={}
        self.waiting={}

    def __call__(self,engine,state,image):
        start=perf_counter()
        layer=self.layers.view(engine,state,image)
        self.cost.append(1000*(perf_counter()-start))
        n=state.seq
        require(n==image.seq and n not in self.stage,"mixed_exposure")
        if state.single or state.joint:
            require(layer is None and engine.active.screen is not None,"mixed_mode")
            self.stage[n]="joint" if state.joint else "single"
            return
        if layer is None:
            self.stage[n]="clear"
            return
        x,y=layer.pixels.T
        self.stage[n]=layer.kind
        require(layer.seq==n and layer.epoch==state.epoch and not layer.metric_authorized
                and not hasattr(layer,"dims") and len(x)==len(layer.xyz)>0
                and image.trusted[y,x].all() and np.isfinite(layer.xyz).all(),"stale_patch")
        if layer.kind=="live_points":
            require(layer.first is None and np.array_equal(layer.code,image.q[y,x]),
                    "altered_raw")
            return
        require(len(x)>=12 and np.all(np.abs(image.q[y,x].astype(int)-layer.code)<.32*64),
                "incorrect_q")
        if layer.kind=="pending_surface":
            t=engine.active.timeline
            loss=engine.losses[-1]
            require(n>=layer.first+4 and not t.entries and not t.latest
                    and engine.active.log[-1][1]=="busy" and n<t.wait==loss["wait"]
                    and loss["epoch"]+1==engine.epoch and layer.first>=loss["restart"],
                    "pending_without_reservation")
            self.waiting[n]=layer.first
            return
        require(layer.kind=="visible_surface" and n>=layer.first+2,"unsupported_kind")
        self.count[n]=len(x)
        self.owners[n]=layer.first
        self.states[(engine.epoch,layer.first)]+=1

    def check(self,out,rows,times):
        r=grade(self,out,rows,times)
        require(list(self.stage)==list(rows)==list(times),"incomplete")
        stats=[]
        for event in out["losses"]:
            first=event["revoked"]
            require(all(self.stage[n]=="clear" for n in self.stage
                        if first<=n<event["restart"]),"not_cleared")
            def point(kind):
                n=next((k for k,v in self.stage.items()
                        if rows[k].epoch==event["epoch"]+1 and v==kind),None)
                return [n,round((times[n]-times[first])*1000,2)] if n is not None else None
            stats.append({k:point(k) for k in ("live_points","pending_surface","visible_surface","joint")})
        require(all(z["live_points"] and z["visible_surface"] for z in stats),"no_recovery")
        require(all(n<650 for n in self.waiting) and not set(self.waiting)&set(self.count),
                "late_pending")
        r.update(waiting=list(self.waiting),after_revocation=stats)
        return r


if __name__=="__main__":
    w=During()
    report=w.check(*run(observer=w,payload=True))
    print(json.dumps(report,allow_nan=False))
