"""Predict held-out Q6 from one or three observed native frames.

VGA is ONLY the established E97 development whitelist. HD is ONLY the
three synthetic development suites. Fit without labels. The live request
controller is tested separately, as short VGA groups have only 8 pairs.
"""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np
import psutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT/".sim_out"/"v20"/"live_relief"
sys.path.insert(0,str(ROOT/"software"/"host_pc"))
from geometry_v11.v20 import live_relief as relief, wire
from geometry_v11.v20.auto_pose import Surface
from geometry_v11.v20.perimeter.scene import _floor
from geometry_v11.v20.live_relief.stream import support
from geometry_v11.panels import need
cv2.setNumThreads(1)


def budget():
    info = psutil.Process().memory_info()
    mb = getattr(info,"peak_wset",info.rss)/2**20
    need(mb<320 and psutil.virtual_memory().available>3200*2**20,"memory")
    return round(mb,2)


def versions():
    return {p.relative_to(ROOT).as_posix():sha256(p.read_bytes()).hexdigest()
            for p in (Path(__file__).resolve(),HERE/"summary.py", Path(relief.__file__).resolve(),
                      Path(relief.__file__).resolve().with_name("stream.py"),
                      Path(wire.__file__).resolve(),Path(relief.__file__).resolve().parents[1]
                      /"auto_pose"/"__init__.py")}


def roster(name):
    if name=="e97":
        sys.path.insert(0,str(HERE.parent/"registration"))
        from observations import samples, ungraded
        need(ungraded(),"labels_loaded")
        for key,frames,cam in samples():
            yield key,frames,dict(cam,width=640,height=480)
            del frames
        need(ungraded(),"mixed")
    elif name=="hd":
        sys.path.insert(0,str(HERE.parent/"constrained"))
        import predict as ref
        ref.isolated()
        for suite in ref.SUITES:
            count=0
            for i,frames,c,tag in ref.inputs(suite):
                need(i==count,"source_order")
                count+=1
                yield f"{suite}/{i}",frames,c
                del frames
            need(count==(4 if suite=="shift_walk" else 12),"wrong_suite")
        ref.isolated()
    else:
        raise ValueError("unknown_source")


def static_vga(q,t,c):
    """Standalone VGA proposal. Never use manually supplied corners or ROI."""
    y,x=np.mgrid[2:480:4,2:640:4]
    ray=np.stack([(x-c["cx"])/c["fx"],(y-c["cy"])/c["fy"],np.ones_like(x)],-1)
    d=q[y,x]/64.
    valid=wire.reliable(q[y,x],t[y,x]) & (x-d>=5) & (d>2.+c["d_cx"])
    d-=c["d_cx"]
    p,noise=_floor(ray[valid],d[valid])
    ground=ray@p
    foreground=valid & (d-ground>max(.55,6.*noise))
    # Split connected silhouettes at disparity discontinuities as well
    # as at a missing grid cell. A room wall is not a box proposal.
    remaining=cv2.erode(foreground.view("u1"),np.ones((3,3),"u1"))
    flood=np.pad((~foreground).view("u1"),1,constant_values=1)
    depth=d.astype("f")
    step=float(np.clip(4.*np.linalg.norm(p[:2])/c["fy"]+4.*noise,.8,1.6))
    options=[]
    for _ in range(96):
        if not cv2.countNonZero(remaining):
            break
        start=cv2.minMaxLoc(remaining)[3]
        n,_,_,(a,b,w,h)=cv2.floodFill(depth,flood,start,0.,step,step,
                                     8|cv2.FLOODFILL_MASK_ONLY|(2<<8))
        mask=flood[1:-1,1:-1]==2
        remaining[mask]=0
        flood[1:-1,1:-1][mask]=1
        if (n>=max(48,.2*w*h) and min(w,h)>=6 and min(a,b)>=2 and a+w<=158 and b+h<=118
                and np.all(x[mask]-q[y[mask],x[mask]]/64.>=8.) and (ground[mask]>2.).any()):
            options.append((n,mask))
    else:
        raise ValueError("clutter")
    options.sort(key=lambda item:-item[0])
    need(options and (len(options)==1 or options[0][0]>=2*options[1][0]),"no_target")
    return p,options[0][1]


def detect(f,c):
    q,t=f["disp_q"],f["conf"]
    if q.shape==(720,1280):
        app=Surface(c)
        result=app.candidates(q,t)
        need(result is not None, "no_target")
        down,mask=support(app),result[1]
    else:
        down,mask=static_vga(q,t,c)
    return relief.build(c,down,mask,q,t)


def evaluate(frames,cam):
    try:
        s=detect(frames[0],cam)
        for f in frames[1:3]:
            s.confirm(f["disp_q"],f["conf"])
    except (ValueError,np.linalg.LinAlgError,FloatingPointError) as err:
        return dict(reason=str(err)[:80])
    # Three-frame control uses only the same validation prefix. No truth,
    # trimming on the scored residual, smoothing of the FPGA disparity,
    # selection of a favourable eye or later re-estimation.
    init=np.stack([f["disp_q"][s.y,s.x] for f in frames[:3]])
    confidence=np.stack([f["conf"][s.y,s.x] for f in frames[:3]])
    valid=wire.reliable(init,confidence).all(0)
    baseline=np.median(init,axis=0)/64.
    prefix=np.stack((s.initial,baseline,s.estimated))
    diffs=[]
    valid_frames=0
    for f in frames[3:]:
        q,t=f["disp_q"],f["conf"]
        good,now,_=s.errors(q,t)
        used=valid & good
        diffs.append(np.abs(prefix[:,used]-now[used]))
        try:
            s.confirm(q,t)
        except ValueError:
            pass
        else:
            valid_frames+=1
    samples=np.concatenate(diffs,axis=1)
    if samples.shape[1]<24:
        return dict(reason="few_validation_rays",proposed=True)
    return dict(reason="ok",planes=len(s.groups),samples=samples.shape[1],
                exposures=len(frames)-3,supported=valid_frames,
                median_px=np.median(samples,axis=1).tolist(),
                mae_px=samples.mean(axis=1).tolist(),
                p90_px=np.percentile(samples,90,axis=1).tolist())


def path(name,run):
    need(name in ("hd","e97") and run.isascii() and run.isdecimal() and len(run)==2,"run_name")
    target=OUT/(name+run+".json")
    need(target.resolve()==target,"alias")
    return target


def emit(target,obj):
    body=json.dumps(obj,sort_keys=True,allow_nan=False,separators=(",",":")).encode("ascii")
    target.parent.mkdir(parents=True,exist_ok=True)
    with target.open("xb") as stream:
        stream.write(body)
    print("SEALED",sha256(body).hexdigest(),"peak_mib",budget())


def run(name,number):
    path0=path(name,number)
    need(not path0.exists(),"already_done")
    versions0=versions()
    rows={}
    for key,frames,cam in roster(name):
        budget()
        need(key not in rows and len(frames)==(8 if name=="e97" else 11),"repeated_or_short")
        t=perf_counter()
        result=evaluate(frames,cam)
        rows[key]=dict(result,ms=(perf_counter()-t)*1000.)
        del frames
    need(len(rows)==(27 if name=="e97" else 28) and versions()==versions0,"changed")
    print(name,Counter(r["reason"] for r in rows.values()),flush=True)
    emit(path0,dict(suite=name,development=True,physical=False,authorized=False,
                    versions=versions0,rows=rows))


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("suite",choices=("hd","e97"))
    parser.add_argument("run")
    args=parser.parse_args()
    run(args.suite,args.run)
