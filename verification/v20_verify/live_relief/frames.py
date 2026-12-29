"""Measure live target support during motion. Synthetic-only local trace.

The trace contains quantized visible points or the actual admitted eight
corners, never a full image, texture, ground truth or production address.
"""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

from replay import run, grade, Watch, np, require
from rejoin import LIVE, HISTORY, budget
from geometry_v11.v20.live_relief.layers import Layers

ROOT = Path(__file__).resolve().parents[3]
TRACE = ROOT/".sim_out"/"v20"/"live_relief"
KINDS=("none","live_points","visible_surface","single","joint")


class Trace(Watch):
    def __init__(self):
        super().__init__()
        self.layers=Layers()
        self.items={}

    def __call__(self,engine,state,image):
        start=perf_counter()
        layer=self.layers.view(engine,state,image)
        self.cost.append(1000*(perf_counter()-start))
        seq=state.seq
        if state.single or state.joint:
            require(not layer and engine.active.screen is not None,"mixed")
            xyz=np.asarray(engine.active.screen.geometry["corners"])
            require(xyz.shape==(8,3),"invalid_cuboid")
            kind="joint" if state.joint else "single"
        elif layer is not None:
            require(not layer.metric_authorized and layer.epoch==state.epoch and
                    layer.seq==seq==image.seq and not hasattr(layer,"dims"),"preview")
            x,y=layer.pixels.T
            require(len(x)==len(layer.xyz)>0 and image.trusted[y,x].all(),"native")
            kind,xyz=layer.kind,layer.xyz
            if kind=="visible_surface":
                require(layer.first+2<=seq and np.all(
                    np.abs(image.q[y,x].astype(int)-layer.code)<.32*64),"stale")
                self.count[seq]=len(x)
                self.owners[seq]=layer.first
                self.states[(engine.epoch,layer.first)]+=1
            else:
                require(kind=="live_points" and layer.first is None
                        and np.array_equal(layer.code,image.q[y,x]),"smoothed_moving")
        else:
            self.items[seq]=(0,b"")
            return
        # One point for each supported native ray. Quantization applies
        # to the local viewer only and is never returned to the solver.
        need=np.rint(xyz*4.)
        require(np.all(np.abs(need)<32768),"trace_range")
        self.items[seq]=(KINDS.index(kind),need.astype("<i2").tobytes())


def check(trace,result,rows,times):
    visual=grade(trace,result,rows,times)
    data=trace.items
    require(list(data)==list(rows) and result["live"]==LIVE and result["history"]==HISTORY,
            "changed_stream")
    require(all(not data[i][0] for i in [*range(1,19),540,558,*range(1167,1181)]),
            "empty_or_revoked")
    require(all((t[0]==4)==rows[n].joint and (t[0]==3)==rows[n].single
                for n,t in data.items()),"wrong_status")
    counts=Counter(KINDS[x[0]] for x in data.values())
    handovers=[]
    for e in result["losses"]:
        start=e["revoked"]
        def first(kinds):
            n=next((k for k,v in data.items() if k>=start and rows[k].epoch==e["epoch"]+1
                    and v[0] in kinds),None)
            return [n,round((times[n]-times[start])*1000,2)] if n is not None else None
        handovers.append(dict(from_seq=start,points=first((1,)),walls=first((2,)),joint=first((4,))))
    require(all(r["points"] and r["walls"] for r in handovers),"blank")
    return dict(visual,states=dict(counts),after_gap=handovers)


def write(trace,result,rows,times,report,dest):
    from base64 import b64encode
    start=times[1]
    records=[]
    for seq,(kind,body) in trace.items.items():
        records.append([seq,round((times[seq]-start)*1000,3),rows[seq].epoch,
                        kind,b64encode(body).decode("ascii")])
    payload=dict(analytic_only=True,device=False,authority=False,display=False,
                 live=LIVE,history=HISTORY,mean=result["mean"],missing=result["missing"],
                 minimum=result["minimum_counts"],counts=report["states"],rows=records)
    dest.parent.mkdir(exist_ok=True,parents=True)
    with dest.open("x",encoding="ascii") as stream:
        json.dump(payload,stream,separators=(",",":"),allow_nan=False)
    print("SAVED",sha256(dest.read_bytes()).hexdigest(),budget(),flush=True)


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("number")
    arg=p.parse_args().number
    require(arg.isdecimal() and arg.isascii() and len(arg)==2,"number")
    path=TRACE/("arrival"+arg+".json")
    require(not path.exists() and path.resolve()==path,"choose_new_number")
    trace=Trace()
    result,rows,times=run(observer=trace)
    report=check(trace,result,rows,times)
    print(json.dumps(report,allow_nan=False),flush=True)
    write(trace,result,rows,times,report,path)
