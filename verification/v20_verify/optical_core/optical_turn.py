"""Same eight raw exposure pairs through matched analytic and real RTL Q6.

Reuses the signed baseline and the three-turn competition mechanisms.
The camera is virtual. No calibration record, physical data or holdout.
"""
import argparse
import json
from pathlib import Path

import turn_resolve as policy
from turn_resolve import run as trial, compare, digest, require
from rotation import write, sim, np, cv2, fingerprint


def sources():
    extra = [*trial.sources(),Path(__file__)]
    return dict(arms=trial.rot.sources(*extra),selection=policy.sources())


def predict(target,base,seal,job_a,job_b):
    cv2.setNumThreads(1)
    folder=compare.folder_name(target)
    folder.mkdir()
    inp=compare.folder_name(base)/"predictions.json"
    require(digest(inp)==seal,"unsealed_baseline")
    prev=json.loads(inp.read_bytes())
    require(prev["kind"]=="verilated" and prev["code"]==compare.code()
            and len(prev["rows"])==13,"changed_setup")
    code=sources()
    roster={}
    for job in (job_a,job_b):
        src=compare.folder_name(job)
        log=json.loads((src/"trial.json").read_bytes())
        done=json.loads((src/"complete.json").read_bytes())
        require(done["start"]==digest(src/"trial.json"),"changed_job")
        for key,tag in zip(log["ids"],done["receipts"],strict=True):
            require(key not in roster,"duplicate_job")
            roster[key]=(job,tag)
    require(sorted(roster)==list(range(13)),"incomplete_inputs")
    runs = {}
    rows = {}
    all_data = {}
    for label in ("rtl","paired"):
        runs[label]=trial.Series(seal)
        rows[label]=[]
        all_data[label]=[]
    with (folder/"events.jsonl").open("x",encoding="ascii") as fp:
        for i, item in enumerate(prev["rows"]):
            job,tag=roster[i]
            frames,manifest,receipt=compare.read(job,i)
            require(i==item["rtl_group"] and tag==receipt==item["receipt"],"wrong_input")
            noisy,cam=compare.d.generated(i)
            twin=[]
            for a,b in zip(noisy,frames,strict=True):
                layer=a.copy()
                layer["left"],layer["right"]=b["left"],b["right"]
                layer.flags.writeable=False
                twin.append(layer)
            for name,src,exposures in (("rtl",item,frames),("paired",item["reference"],tuple(twin))):
                require(fingerprint(exposures)==src["pixel_sha256"] and cam==src["cam"]==manifest["cam"],
                        "camera_or_pixels")
                old=dict(src["complete"],facets=src["primary"]["facets"],cam=cam,
                         source=src["primary"]["source"],pixel_sha256=src["pixel_sha256"])
                new=runs[name](exposures,cam,old)
                require(fingerprint(exposures)==src["pixel_sha256"],"modified_exposure")
                new.update(pixel_sha256=src["pixel_sha256"],cam=cam)
                rows[name].append(old)
                all_data[name].append(new)
                print(json.dumps([name,new],sort_keys=True,allow_nan=False),file=fp,flush=True)
            print(i,all_data["rtl"][-1]["extent"]["reason"],all_data["rtl"][-1]["turn"]["reason"])
            del frames,twin,noisy,exposures
    selected={}
    for name in rows:
        groups=policy.evaluate(rows[name][:-1], all_data[name][:-1])
        control=policy.alternatives(rows[name][-1],all_data[name][-1])
        selected[name]=dict(poses=all_data[name], groups=groups, empty=control)
    require(code==sources(),"changed_method")
    print("PREDICT",write(folder/"model.json",dict(sets=selected, sources=code,
                                                   base=seal, physical=False, blind=False)))


def report(name,seal):
    from turn_grade import grade, score, CHANGES
    folder=compare.folder_name(name)
    inp=folder/"model.json"
    require(digest(inp)==seal,"changed_predictions")
    run=json.loads(inp.read_bytes())
    require(run["sources"]==sources() and not run["physical"] and not run["blind"],
            "scope")
    plan=list(compare.d.capture_plan())
    groups=[([v[0] for v in plan[k:k+3]],plan[k][1],None) for k in range(0,12,3)]
    out={}
    for label,data in run["sets"].items():
        print(label)
        total=grade(data["groups"],groups)
        total["empty"]={k:score(plan[-1][0],data["empty"][k]) for k in CHANGES}
        out[label]=total
        for k,row in enumerate(total["images"]):
            print(k, "old/guarded", row["primary"]["pass_all"],
                  np.round(row["guarded"].get("errors_pct",[]),2))
        print("empty", [v["false_positive"] for v in total["empty"].values()])
    print("SCORE",write(folder/"score.json",dict(results=out,seal=seal)))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    sub=ap.add_subparsers(required=True)
    p=sub.add_parser("predict")
    for key in ("target","base","seal","job_a","job_b"):
        p.add_argument(key)
    p.set_defaults(fn=predict)
    p=sub.add_parser("report")
    p.add_argument("name")
    p.add_argument("seal")
    p.set_defaults(fn=report)
    values=vars(ap.parse_args())
    fn=values.pop("fn")
    fn(**values)
