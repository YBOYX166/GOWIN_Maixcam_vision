"""RAM-only finite-face validation on an already qualified 42 Hz source.

Never writes photographs, dimensions, poses or board configuration. A
six-point response counts only as another optical observation, not a cuboid.
"""
import argparse
from collections import Counter
from pathlib import Path
import time

from dev_roll import require, save
import finite_compare as experiment
import probe_replay
from selection import current_trial, data
from prove_live import session, cloud_input
from light_repeat import Tap
from geometry_v11 import measure
from geometry_v11.quality.scoped_motion import Rays
from geometry_v11.v19 import acquire
from geometry_v11.optics import native
from geometry_v11.studio import cadence


def signatures():
    from dev_roll import version
    return experiment.sources() | version(Path(__file__),Path(probe_replay.__file__),
                                          Path(__file__).with_name("light_repeat.py"))


def open_one(geom,cam,rays,rows):
    raw,_=acquire.verified(geom,rows)
    try:
        zones,ev,_,box,_=probe_replay.open_anchor(raw,cam,rays)
    except measure.NUMERIC as exc:
        return {"refusal":str(exc)[:72]}
    trace={}
    options=experiment.ray.open_candidates(ev,raw,cam,box,trace,zones=zones)
    info=experiment.compact(trace,("open_wall","open_edges","confirmed_faces",
                                   "proposing","elapsed_ms","reason"))
    result={}
    for key in experiment.ray.METHODS:
        model=options[key]
        if "reason" not in model:
            require(model["method"]=="diagnostic_open_faces" and len(model["corners"])==6
                    and model["diagnostic_only"] and not model["floor_observed"]
                    and model["accuracy_verified"] is False and "dims" not in model,
                    "closed or unverified model promoted")
        else:
            require(set(model)=={"reason"},"geometry on a refusal")
        result[key]=model.get("reason","two_faces")
    return {"methods":result,"audit":info}


def run(proof,count):
    require(1<=count<=32 and native.connect(),"requirements")
    current_trial(data(proof))
    binding,geom,grid=session(proof)
    require(cadence.speed(geom)==42 and geom.wire.epoch==99,
            "requires a registered enhanced 42 Hz profile")
    before=signatures()
    seen=set()
    out=[]
    tap=Tap()
    cam,rays=measure.camera(geom),Rays(grid)
    reader=cloud_input
    if binding["transport"]=="OSR3":
        from geometry_v11.v19 import osr3_live as reader
    with reader.live(geom,grid,reader="iocp",transport=binding["transport"],on_frame=tap) as rx:
        tap.view=rx
        for i in range(count):
            tap.arm()
            until=time.perf_counter()+10.
            while not tap.ready.wait(.04) and not rx.closed and time.perf_counter()<until:
                rx.drain()
            require(tap.ready.is_set() and not rx.closed,"no camera")
            rows=tap.take()
            ids={f["frame_id"] for f in rows}
            require(len(ids)==8 and seen.isdisjoint(ids),"reused frame")
            seen.update(ids)
            result=open_one(geom,cam,rays,rows)
            out.append(dict(first=rows[0]["frame_id"],last=rows[-1]["frame_id"],**result))
            del rows
            rx.drain()
    current_trial(data(proof))
    require(len(seen)==8*count and before==signatures(),"inputs changed")
    for key in experiment.ray.METHODS:
        print(key,dict(Counter(item.get("refusal") or item["methods"][key] for item in out)))
    save("finite_live",dict(type="finite_open",proof=proof,receiver=binding["receive_proof"],
            sources=before,closed=False,metric=False,qualifies_rate=False,numeric_only=True,
            events=out,resets=tap.breaks))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("proof")
    p.add_argument("--count",type=int,default=8)
    run(**vars(p.parse_args()))
