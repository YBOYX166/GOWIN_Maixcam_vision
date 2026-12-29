"""Small causal test of the new selector after a known history reservation.

Exercise only the LIVE observer from restart to the first confirmed points.
No background threads, history producer, solve, display, or throughput claim.
"""
from argparse import ArgumentParser
from base64 import b64decode
from collections import Counter
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace as NS

import psutil
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"analytic_walk"))
from rejoin import trajectory, require
from motion_rig import PROFILE,Projector,STEP,np
from geometry_v11.v20.auto_pose.timeline import Timeline,LAG,CLOSE,DRAIN
from geometry_v11.v20.live_relief.layers import raw_patch
from geometry_v11.v20.live_relief.pending import Tap, Pending

PIN="ba1f04d65018ee2b7e7ddd07990dba542a3f7f8847e0ecc5a836b0dce532b3ae"
ROOT=Path(__file__).resolve().parents[3]
STOP=549+LAG+CLOSE+DRAIN
# This trace (arrival01) still drained epoch 2 on 559. Do not import
# the timing of a different scheduler run even if its camera CRC agrees.
RESTART=560


def budget():
    mem=psutil.Process().memory_info()
    peak=getattr(mem,"peak_wset",mem.rss)/2**20
    require(peak<225 and psutil.virtual_memory().available>2560*2**20,"memory")
    return round(peak,1)


def observed_events():
    trace=ROOT/".sim_out/v20/live_relief/arrival01.json"
    require(trace.resolve()==trace and trace.stat().st_size<4*2**20,"trace_path")
    raw=trace.read_bytes()
    require(sha256(raw).hexdigest()==PIN,"other_experiment")
    data=json.loads(raw)
    require(data["analytic_only"] and not data["device"] and not data["authority"],"not_fixture")
    require(next(n for n,_,e,*_ in data["rows"] if e==3)==RESTART,"different_drain")
    return {i:(k,b64decode(blob)) for i,_,_,k,blob in data["rows"] if RESTART<=i<=STOP+2}


def run(*,compare,payload=False):
    budget()
    if payload:
        from packed_camera import ProjectedPayload
        cam=ProjectedPayload(811)
    else:
        cam=Projector(811)
    schedule=trajectory(cam.left.angles)
    timeline=Timeline(cam.cam)
    timeline.wait=STOP
    plane=timeline.selector.plane
    timeline.selector.plane=Tap(plane)
    session=NS(camera=cam.cam,timeline=timeline,failure=None,track=NS(failure=None))
    engine=NS(profile=PROFILE,active=session,closed=False,failure=None,draining=False,epoch=3,
              losses=[dict(epoch=2,restart=RESTART,wait=STOP)])
    pending=Pending()
    trial=Pending(stable_only=False)
    early=[]
    records,phase,issued=[],Counter(),[]
    trace={}
    # Advance exactly the same projection noise. Arm no requests. Projection
    # of a right image has no effect on the main camera random sequence.
    for seq,pose in enumerate(schedule[:STOP+2],1):
        if seq%25==0:budget()
        frame,_=cam.capture(seq,pose,False,segment=2 if seq>=558 else int(seq>=540))
        if seq<RESTART:
            continue
        f=replace(frame,complete_s=perf_counter())
        session.last=engine.previous=f
        status=timeline.live(f)
        session.log=[status]
        event=NS(single=False,joint=False,seq=seq,epoch=engine.epoch)
        candidate=trial.view(engine,event,f)
        if candidate and candidate.kind=="pending_surface":
            early.append(seq)
        view=pending.view(engine,event,f)
        if status[1]=="request":
            issued.append(seq)
        if status[1]=="busy":
            require(not timeline.entries and not timeline.latest,"early_request")
        if view:
            x,y=view.pixels.T
            require(not view.metric_authorized and f.trusted[y,x].all()
                    and view.seq==seq and not hasattr(view,"dims"),"stale")
            if view.kind=="pending_surface":
                require(status[1]=="busy" and view.first+4<=seq<STOP
                        and early[-3:]==[seq-2,seq-1,seq]
                        and candidate.first==view.first and np.array_equal(candidate.xyz,view.xyz),
                        "busy_only")
            if view.kind=="visible_surface":
                require(status[1]=="held" and view.first==STOP and seq>=STOP+2,"request_only")
        mode=view.kind if view else "none"
        records.append((seq,status[1],mode))
        phase[mode]+=1
        # Reproduce the old mask by explicitly re-running the original plane
        # segmentation, independent of Tap. Keep only quantized bytes for the
        # optional equality check; discard them before returning the report.
        if seq<STOP+2:
            v=raw_patch(plane,f,engine.epoch) if plane.level is not None else None
            if mode!="pending_surface":
                require((view is None)==(v is None),"different_mask_availability")
                if v is not None:
                    require(np.array_equal(v.xyz,view.xyz) and np.array_equal(v.code,view.code)
                            and np.array_equal(v.pixels,view.pixels),"different_raw")
        else:
            v=view
        trace[seq]=((0,b"") if v is None else
                    (2 if seq==STOP+2 else 1,np.rint(v.xyz*4).astype("<i2").tobytes()))

    require(issued==[STOP] and len(timeline.entries)==1,"altered_protocol")
    require(records[-1][2]=="visible_surface","no_fresh_request")
    if compare:
        require(observed_events()==trace,"changed_reference")
    first={k:next(n for n,_,m in records if m==k) for k in phase}
    changes=[r for i,r in enumerate(records) if not i or r[1:]!=records[i-1][1:]]
    first_busy=next(n for n,s,_ in records if s=="busy")
    require(early[0]==first_busy+2,"wrong_pending_start")
    shown=[n for n,_,k in records if k=="pending_surface"]
    require(early==[630,631,*range(642,650)] and shown==list(range(644,650)),
            "different_trace")
    delta=first["visible_surface"]-first["pending_surface"]
    print(json.dumps(dict(source="synthetic_selector_only",peak_mib=budget(),
                          from_complete_payload=payload,
                          request=issued,compared=len(trace) if compare else 0,
                          first=first,counts=phase,first_busy=first_busy,changes=changes,
                          early=early,shown=shown,periods_saved=delta,
                          nominal_ms=round(STEP*delta*1000.,3),
                          measurement=False,clock_measured=False)))


if __name__=="__main__":
    pa=ArgumentParser()
    pa.add_argument("--compare",action="store_true")
    pa.add_argument("--payload",action="store_true")
    opt=pa.parse_args()
    run(compare=opt.compare,payload=opt.payload)
