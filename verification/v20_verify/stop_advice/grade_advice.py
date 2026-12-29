"""Bind frozen warnings to the original, already-graded three LIVE witnesses."""
import sys
from collections import Counter
from predict_advice import (file,freeze,write,io,require,room,digest,mobile,priors,
                            PRIOR,SUITES,STYLES)


SCORE = "6378ad0d2f7887b1cbede11c2209c95f4310f4d262f77049498aab0eea27eef2"


def table(flags):
    # Only location and native observations enter the flags, never the grade.
    out = Counter()
    for warning,fail in flags:
        out[("warn" if warning else "quiet")+("_fail" if fail else "_ok")]+=1
    return {k:out[k] for k in ("warn_fail","warn_ok","quiet_fail","quiet_ok")}


def run(number,seal):
    room()
    source=file(number,"pose")
    target=file(number,"result")
    require(not target.exists() and digest(source)==seal,"not_frozen")
    batch=io.read(source)
    code=freeze()
    previous=priors(code)
    require(batch["source"]==code and batch["prior"]==PRIOR and batch["synthetic"] is True
            and all(batch[k] is False for k in ("physical","blind","eligible")),"wrong_scope")
    stamps=[]
    for (suite,i),(tokens,_,_) in previous.items():
        for j in range(3):
            stamps.append((suite,i,j,tokens[4*i+j]))
    require(len(stamps)==21 and stamps==[(r["suite"],r["index"],r["stop"],r["receipt"])
            for r in batch["stops"]],"changed_inputs")
    for r in batch["stops"]:
        require(set(r["advice"])==set(STYLES) and all(v["diagnostic_only"] is True
                and not v["metric_authorized"] and not v["accuracy_verified"]
                for v in r["advice"].values()),"unexpected_authority")
    folder=mobile.dest("prediction_constrained01")
    report=folder/"diagnostics.json"
    require(digest(report)==SCORE,"wrong_grade")
    evidence=io.read(report)
    require(evidence["input"]==PRIOR and evidence["diagnostic_only"] is True,"other_grade")
    failures=[]
    detail=[]
    actors=[]
    controls=[]
    for slot,(name,sig) in enumerate(io.read(folder/"manifest.json")["trials"]):
        suite,idx,_,_=stamps[slot*3]
        require(name==f"{suite}_{idx}.json" and digest(folder/name)==sig,"lost_binding")
        row=io.read(folder/name)
        grade=evidence["results"][name[:-5]]
        if not grade["same"]:
            require(not grade["accepted"],"bad_identity_control")
            controls.append(slot)
            continue
        require(grade["linked"]["five"],"missing_numeric_baseline")
        before=len(failures)
        for stop,result in enumerate(row["decision"]["detail"]["checks"]["linked"]):
            frames=result["frames"]
            require(len(frames)==3,"invalid_live")
            failed=sum(any(f[key]!="ok" for key in ("old","full","border")) for f in frames)
            failures.append(failed)
            detail.append(batch["stops"][slot*3+stop]["advice"])
        require(len(failures)==before+3,"bad_count")
        actors.append(slot)
    require(len(controls)==2 and len(actors)==5 and len(failures)==15 and
            sum(failures)==12 and sum(bool(f) for f in failures)==5,"baseline_changed")
    out=dict(input=seal,source=PRIOR,score=SCORE,stops=len(detail),controls=len(controls),
             eligible=False,physical=False,synthetic=True,blind=False,advice={})
    for key in STYLES:
        signals=[d[key] for d in detail]
        types=Counter((d["status"],bool(f)) for d,f in zip(signals,failures,strict=True))
        item=dict(by_reason={s+"_"+("fail" if bad else "ok"):n for (s,bad),n in types.items()})
        for tag in ("geometry","watch","native_roof","insufficient","caution"):
            item[tag]=table([(d.get(tag,False),f) for d,f in zip(signals,failures,strict=True)])
        out["advice"][key]=item
        print(key,item["caution"],item["by_reason"])
    room()
    require(digest(source)==seal and digest(report)==SCORE and freeze()==code,"drift")
    write(target,out)


if __name__=="__main__":
    run(*sys.argv[1:])
