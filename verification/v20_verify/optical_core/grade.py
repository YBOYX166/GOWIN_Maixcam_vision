"""Post-seal scoring. Never used for model finding, angle choice or ranking."""
import argparse
import json
from itertools import product
from pathlib import Path
import numpy as np

from compare import code, folder_name
from drive import sim, capture_plan, require, write, digest
from hd_score import score

STAGES=("primary","angles","complete")


def summarize(rows):
    data={}
    for key in STAGES:
        real=[x[key] for x in rows if x["form"]!="empty"]
        matched=[x["errors_pct"] for x in real if "errors_pct" in x]
        data[key]=dict(total=len(real), count=len(matched),
                       sides=sum(r["pass_sides"] for r in real),
                       all=sum(r["pass_all"] for r in real),
                       false=sum(r[key].get("false_positive",False) for r in rows),
                       p50=np.median(matched,axis=0).round(3).tolist() if matched else None,
                       p90=np.percentile(matched,90,axis=0).round(3).tolist() if matched else None,
                       lost=sum(r["primary"].get("pass_all",False) and
                                not r[key]["pass_all"] for r in rows))
    return data


def analyze(data, plan, key=None):
    rows=[]
    for (scene,mode),raw in zip(plan,data,strict=True):
        entry = raw if key is None else raw[key]
        require(entry["cam"]==sim.camera(mode), "sensor mismatch")
        row = dict(sim.truth(scene,mode), pixel_sha256=entry["pixel_sha256"])
        for arm in STAGES:
            choice=entry[arm]
            row[arm]=dict(score(scene,choice["model"]),reason=choice["reason"])
        rows.append(row)
    table={"total":summarize(rows)}
    for col in ("mode","distance","yaw","form","material"):
        for k in sorted({f[col] for f in rows}):
            table[f"{col}/{k}"]=summarize([v for v in rows if v[col]==k])
    return dict(rows=rows,table=table)


def grade(name, seal):
    root=folder_name(name)
    path=root/"predictions.json"
    require(digest(path)==seal,"mismatched_seal")
    d=json.loads(path.read_bytes())
    require(not d["physical"] and not d["blind"] and d["sensor_model"]=="synthetic" and
            d["code"]==code() and d["kind"] in ("verilated","analytic"),"mixed_experiment")
    rtl=d["kind"]=="verilated"
    plan=([(s,m) for s,m,_ in capture_plan()] if rtl else
          list(product(sim.matrix(),("hd_crop","hd_wide"))))
    require(len(plan)==len(set(r["pixel_sha256"] for r in d["rows"])),"roster")
    result=dict(physical=False,blind=False,source=seal,scorer=digest(Path(__file__)))
    result["trial"]=analyze(d["rows"],plan)
    if rtl:
        require([r["rtl_group"] for r in d["rows"]] ==list(range(len(plan))),"order")
        result["same_raw_noisy"]=analyze(d["rows"],plan,"reference")
    for trial in ("trial","same_raw_noisy"):
        if trial not in result:
            continue
        t=result[trial]
        print(trial, t["table"]["total"])
        if rtl:
            for i,r in enumerate(t["rows"]):
                print(i,r["primary"]["reason"],r["complete"]["reason"],
                      np.round(r["complete"].get("errors_pct",[]),3))
        else:
            for k,table in t["table"].items():
                if k.startswith(("yaw/","distance/","mode/")):
                    print(k,[tuple(table[a][x] for x in ("count","sides","all","false")) for a in STAGES])
    print("SCORE", write(root/"grade.json", result))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("trial")
    ap.add_argument("seal")
    args=ap.parse_args()
    grade(args.trial,args.seal)
