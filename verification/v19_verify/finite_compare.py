"""E97 development comparison. Only calibration and eight stereo pairs enter predict.

The three challengers all start from the unrefined optical nomination. Results
are never filled from the control. No scoring routine is imported by this file.
"""
from collections import Counter
from pathlib import Path
from time import perf_counter
import sys

import dev_roll as d
import precision_benchmark as control
import floor_rim_study as floor
import solid_ray_study as ray
from geometry_v11 import measure
from geometry_v11.optics import native
from geometry_v11.v19 import acquire

METHODS = ("refine","floor_rim","rays","transfer")


def sources():
    core = control.source()
    scripts = [Path(mod.__file__).resolve() for mod in (floor,ray,ray.geo,ray.rim)]
    files = d.version(Path(__file__).resolve(),*scripts)
    # Include the exact library and installation stamps of the control.
    d.require(all(k not in files or files[k] == value for k,value in core.items()),
              "source changed during freeze")
    return dict(files,**core)


def compact(trace,fields):
    return {k:trace[k] for k in fields if k in trace}


def predict(frames,cam):
    d.require(len(frames)==8 and all(not f.flags.writeable for f in frames)
              and set(cam)=={"fx","fy","cx","cy","baseline_mm","d_cx"},"input schema")
    cold={}
    t=perf_counter()
    try:
        initial=acquire.cold(frames,dict(cam),trace=cold,uprights=False)
    except measure.NUMERIC as exc:
        veto=str(exc)[:72]
        return {k:dict(reason=veto) for k in METHODS} | {"audit":{"cold_refusal":veto}}
    stage=dict(seed_ms=(perf_counter()-t)*1000., family=initial.proposal["method"])
    out={"refine":control._review(initial,frames,"refine")}
    ft,rt={},{}
    out["floor_rim"]=floor.predict(initial,frames,dict(cam),ft)
    out.update(ray.candidates(initial,frames,dict(cam),rt))
    d.require(set(out)==set(METHODS),"missing challenger")
    for decision in out.values():
        if "dims" in decision:
            d.require("reason" not in decision and decision.get("accuracy_verified") is False
                      and len(decision["corners"])==8,"open or unverified model promoted")
        else:
            d.require(bool(decision.get("reason")) and "corners" not in decision, "missing refusal")
    stage["floor"]=compact(ft,("reason","elapsed_ms","geometry_ms","accepted"))
    stage["rays"]=compact(rt,("reason","elapsed_ms","confirmed_faces","proposing","local_floor_halves"))
    for key in ray.METHODS:
        if key in rt:
            stage[key+"_check"]=compact(rt[key],("reason","applied","common_transfer_faces"))
    return out | {"audit":stage}


def main():
    d.require("grade" not in sys.modules and "joint_score" not in sys.modules,"grader already loaded")
    before=sources()
    d.require(native.connect(),"missing verified optics")
    rows={}
    for key,frames,cam in control.samples():
        d.require(key not in rows,"repeated input")
        rows[key]=predict(frames,cam)
    d.require(len(rows)==27 and sources()==before and "grade" not in sys.modules
              and "joint_score" not in sys.modules,"unsealed comparison")
    for key in METHODS:
        print(key,dict(Counter(row[key].get("reason","solved") for row in rows.values())))
    d.save("finite_predictions",dict(type="finite_dev",development_only=True,
           board=False,blind=False,accuracy_verified=False,source=before,methods=list(METHODS),rows=rows))


if __name__=="__main__":
    main()
