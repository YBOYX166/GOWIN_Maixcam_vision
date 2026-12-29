"""Locked 720p development stops, first eight observations only. No score data."""
from collections import Counter
from pathlib import Path
import re
import sys
from time import perf_counter
import psutil

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"continuity"))
from native_limits import (PRIOR,priors,bindings,inputs,SUITES,ROOT,hd,io,isolated,
                           require,digest,peak,np,mobile)
from geometry_v11.v20 import stop_advice

STYLES = ("last","recent")


def room():
    require(psutil.virtual_memory().available>2500*2**20 and peak()<225,"postpone_low_ram")


def freeze():
    return {**bindings(),**{p.relative_to(ROOT).as_posix():digest(p)
            for p in (Path(stop_advice.__file__),HERE/"predict_advice.py",HERE/"grade_advice.py")}}


def file(number,report):
    require(re.fullmatch(r"[0-9]{2}",number) and report in ("pose","result"),"invalid_run")
    d=ROOT/".sim_out"/"v20"/"stop_advice"/number/(report+".json")
    require(d.resolve()==d,"alias")
    return d


def write(target,obj):
    target.parent.mkdir(exist_ok=True,parents=True)
    with target.open("xb") as f:
        f.write(io.text(hd._plain(obj)).encode("utf8"))
    print(target.name,digest(target))


def read_stop(model,cam,begin):
    require(len(begin)==8,"only_eight")
    fields = [(f["disp_q"],f["conf"]) for f in begin[4:8]]
    row = {}
    for key,n in zip(STYLES,(1,4),strict=True):
        start = perf_counter()
        outcome = stop_advice.inspect(model,cam,fields[-n:])
        require(outcome["diagnostic_only"] and not outcome["metric_authorized"] and
                not outcome["accuracy_verified"] and n==outcome["n"],"not_a_decision")
        row[key] = dict(outcome,ms=round(1000*(perf_counter()-start),3))
    return row


def run(number):
    isolated()
    room()
    path=file(number,"pose")
    require(not path.exists() and not file(number,"result").exists(),"new_number_required")
    code=freeze()
    previous=priors(code)
    results = []
    for suite in SUITES:
        ids = []
        for i,frames,cam,receipt in inputs(suite):
            room()
            idx,stop=divmod(i,4)
            stamps,c,models=previous[suite,idx]
            require(i==len(ids) and receipt==stamps[i] and c==cam and receipt not in ids,"wrong_exposure")
            ids.append(receipt)
            if stop!=3:
                results.append(dict(suite=suite,index=idx,stop=stop,receipt=receipt,
                                    advice=read_stop(models[stop],cam,frames[:8])))
            del frames
        require(ids==stamps,"missing_stop")
    isolated()
    room()
    require(len(results)==21 and freeze()==code,"changed_code")
    obj=dict(prior=PRIOR,source=code,stops=results,physical=False,blind=False,eligible=False,
             synthetic=True,peak_mib=peak(),durations={})
    for style in STYLES:
        info=[r["advice"][style] for r in results]
        obj["durations"][style]=np.round(np.percentile([v["ms"] for v in info],[50,95]),3).tolist()
        print(style,Counter(v["status"] for v in info),obj["durations"][style])
    print("peak",obj["peak_mib"])
    write(path,obj)


if __name__=="__main__":
    run(*sys.argv[1:])
