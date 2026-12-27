"""Three local conditioning bounds on existing synthetic 720p observations.

The committed proposal at each stop is the only initialization. This
diagnostic does not use the common fit, motion schedule or truth metadata.
"""
from pathlib import Path
from argparse import ArgumentParser
from time import perf_counter
import ctypes
import sys
from collections import Counter

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"constrained"))
import predict
from predict import (SUITES, inputs, mobile, work, hd, io, require, np, wire,
                     digest, peak, isolated, sources, ROOT)
from geometry_v11.v20 import faceprint
from geometry_v11.v20.continuity import scale_limits

PRIOR="2477b134f6bdeb3565171852e7855e9a6d65ed6e8c7fac6f663ee23665a45bd7"


def room():
    # Windows lab, one small measurement at a time, check both physical and commit headroom.
    status=(ctypes.c_uint64*8)()
    status[0]=ctypes.sizeof(status)
    require(ctypes.windll.kernel32.GlobalMemoryStatusEx(status)
            and status[2]>3*1024**3 and status[4]>8*1024**3, "memory_busy")
    require(io.cv2.getNumThreads()==1 and peak()<235, "resident_limit")


def bindings():
    return {**sources(), Path(__file__).relative_to(ROOT).as_posix():digest(Path(__file__))}


def priors(version):
    root=mobile.dest("prediction_constrained01")
    require(digest(root/"manifest.json")==PRIOR,"missing_independent_source")
    head=io.read(root/"manifest.json")
    require(head["synthetic"] is True and not (head["physical"] or head["blind"])
            and head["suites"]==SUITES and len(head["trials"])==7, "scope")
    require(all(version.get(k)==h for k,h in head["versions"].items()), "source_drift")
    selected={}
    labels=[(suite,k) for suite in SUITES for k in range(1 if suite=="shift_walk" else 3)]
    for (name,i),(file,sha) in zip(labels,head["trials"],strict=True):
        require(file==f"{name}_{i}.json" and digest(root/file)==sha, "invalid_receipt")
        d=io.read(root/file)
        require(d["suite"]==name and d["source"]==SUITES[name] and d["index"]==i, "wrong_context")
        data=work.Plan(d["frozen"].encode("utf8"),d["digest"]).unpack()
        require(d["cam"]==data["cam"] and len(data["independent"])==3, "invalid_stops")
        selected[name,i]=(d["slots"],d["cam"],[e["proposal"] for e in data["independent"]])
    return selected


def run(name):
    room()
    dest=mobile.dest(name)
    require(not dest.exists() and Path(predict.__file__)==HERE.parent/"constrained/predict.py",
            "fresh_result")
    isolated()
    version=bindings()
    registered=priors(version)
    rows=[]
    for suite in SUITES:
        eyes, tails, tokens=[], [], []
        for i,frames,c,receipt in inputs(suite):
            room()
            batch=i//4
            stamps,cam,seeds=registered[suite,batch]
            require(cam==c and len(tokens)==i and receipt not in tokens and receipt==stamps[i],
                    "unexpected_exposure")
            tokens.append(receipt)
            if i%4<3:
                eyes.append(faceprint.average([frames[4:8]])[0])
                tails.append([(f["disp_q"].copy(),f["conf"] & wire.CONF_LIVE) for f in frames[8:]])
            else:
                # The separate negative control has no three physical poses.
                start=perf_counter()
                r=scale_limits.audit(seeds,c,eyes,tails)
                spent=1000.*(perf_counter()-start)
                require(not r["accepted"] and not r["identity_verified"] and
                        not r["metric_authorized"] and r["diagnostic_only"], "not_a_gate")
                rows.append(dict(suite=suite,index=batch,ms=spent,audit=hd._plain(r)))
                print(suite,batch,r["reason"],
                      [(v["status"],round(v["worst"],4)) for v in r.get("bounds",{}).values()])
                eyes.clear()
                tails.clear()
            del frames
        require(tokens==stamps and not eyes and not tails, "incomplete")
    room()
    isolated()
    require(len(rows)==len(registered)==7 and bindings()==version, "sources_changed")
    doc=dict(source=PRIOR, rows=rows, versions=version, time_ms=np.percentile(
             [z["ms"] for z in rows],[50,90]).tolist(),peak_mib=peak(),
             synthetic=True,blind=False,physical=False,eligible=False)
    dest.mkdir(exist_ok=False)
    file=dest/"limits.json"
    with file.open("xb") as out:
        out.write(io.text(doc).encode("utf8"))
    print("peak",doc["peak_mib"],"P50/P90",doc["time_ms"])
    print("audit",Counter(row["audit"]["reason"] for row in rows))
    print("LIMITS",name,digest(file))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("name")
    run(p.parse_args().name)
