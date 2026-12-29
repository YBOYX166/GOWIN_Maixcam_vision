"""Serial E97-only ablation. Compare all poses, including rejected ones.

Prediction is a separate process. It cannot open the archived scoring roll
or any of its labels. Only observations.samples can feed the estimator.
"""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
import re
import sys
from time import perf_counter, sleep

import psutil

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"registration"))
import observations as obs
import predict as registry
import duel_mv
from geometry_v11.v20.face_consensus import solver
from geometry_v11.v20 import face_consensus

tr, d = obs.tr, obs.d
need, np = d.require,d.np
OUT=d.ROOT/".sim_out/v20/face_consensus"
ARMS=("refine",*solver.ARMS)
PRIOR="32edc8ec8cd0386f795af6096f7471ecf3adb0039b61836c448b430a5dae808f"


def budget():
    mem=psutil.Process().memory_info()
    peak=getattr(mem,"peak_wset",mem.rss)/2**20
    need(peak<230,"peak_memory")
    for _ in range(60):
        free=obs.memory()
        if free>2.65:
            break
        need(free>2.5,"low_memory")
        sleep(.2)  # transient pressure: no work or prefetch between groups
    else:
        raise ValueError("memory")
    return round(peak,2)


def version():
    part=(Path(__file__).resolve(),Path(solver.__file__),Path(face_consensus.__file__))
    return {**registry.sources(),**{p.relative_to(d.ROOT).as_posix():registry.sha(p) for p in part}}


def output(run):
    need(re.fullmatch("[0-9]{2}",run),"number")
    f=OUT/("fit"+run+".json")
    need(f.resolve()==f and f.with_suffix(".sha256").resolve()==f.with_suffix(".sha256"),"alias")
    return f


def freeze(f):
    need(not f.exists() and not f.with_suffix(".sha256").exists() and obs.ungraded(),
         "prediction_only_or_existing")
    need(obs.native.connect(),"original_native_evidence")
    binding=version()
    rows={}
    cam=None
    begin=perf_counter()
    for key,frames,current in obs.samples():
        budget()
        if cam is None:
            cam=dict(current)
        need(cam==current and key not in rows and obs.ungraded(),"camera_or_roster")
        initial,baseline,base=tr.anchors(frames,dict(cam))
        def approve(model):
            return duel_mv.validate(frames,initial.chart,base,model,initial.evidence,
                                    baseline.proposal["method"])
        candidates,info=solver.trials(initial,baseline,approve)
        need(baseline is None or tr.shape(baseline.proposal,cam)==base,"mutation")
        row=dict(refine=base,info=tr.clean(info))
        for method in solver.ARMS:
            row[method]=candidates.get(method,base)
        rows[key]=row
        del frames,initial,baseline
        if len(rows)%9==0:
            print("groups",len(rows),"peak_MiB",budget(),flush=True)
    need(len(rows)==27 and version()==binding and obs.ungraded(),"incomplete_or_changed")
    f.parent.mkdir(exist_ok=True,parents=True)
    registry.write(f,dict(kind="e97_faces",rows=rows,camera=cam,development=True,
                         authority=False,source=binding,arms=ARMS,seconds=perf_counter()-begin,
                         peak_mib=budget(),pairs=216))


def validate(f,pin):
    need(obs.ungraded() and registry.sha(f)==pin==f.with_suffix(".sha256").read_text().strip(),
         "changed_digest")
    p=json.loads(f.read_bytes())
    need(p["kind"]=="e97_faces" and p["development"] and not p["authority"] and
         p["pairs"]==216 and p["source"]==version() and p["arms"]==list(ARMS),"protocol")
    from grade_views import verify
    prior,_=verify("first01",PRIOR)
    rows=p["rows"]
    need(set(prior)==set(rows) and len(rows)==27,"roster")
    for key,row in rows.items():
        base=row["refine"]
        old=prior[key]["refine"]
        need(("dims" in base)==("dims" in old),"baseline_changed")
        if "dims" in old:
            for field in ("dims","corners","xyz"):
                need(np.allclose(old[field],base[field],atol=1.e-6,rtol=0.),"different_anchor")
        for k in ARMS:
            model=row[k]
            need(tr.shape(model,p["camera"])==model,"inconsistent_model")
            if k=="refine":
                continue
            used=row["info"].get(k,{}).get("decision")=="used"
            if used:
                need("dims" in model and "dims" in base,"unverified")
            else:
                need(model==base,"silent_substitute")
    # grade_views is deliberately imported in this scoring process only.
    # Its verify() rechecks the previous prediction without opening labels.
    need(registry.sha(f)==pin and tr.ungraded() and "grade" not in sys.modules
         and "joint_score" not in sys.modules,"invalid")
    return p


def summarize(scored,rows):
    from field_lab_score import LIMITS
    objects=[s for s in scored if s["role"]!="empty"]
    empty=[s for s in scored if s["role"]=="empty"]
    measured=[s for s in objects if s["role"]=="measured"]
    need((len(objects),len(empty),len(measured))==(21,6,10),"split")
    def accepted(s,k):
        a=s[k]
        ok=a["pass_sides"]
        volume=ok and abs(np.prod(np.asarray(a["estimate"][:3])/a["truth"][:3])-1.)*100.<LIMITS[s["tier"]]
        return (ok,volume,bool(a.get("pass_all")) if s["role"]=="measured" else False)
    ref=np.array([accepted(s,"refine") for s in objects],bool)
    report={}
    for k in ARMS:
        passed=np.array([accepted(s,k) for s in objects],bool)
        metrics=[s[k]["rel_pct"] for s in objects if "estimate" in s[k]]
        sizes=np.array([e[:3] for e in metrics])
        dist=[s[k]["rel_pct"][-1] for s in measured if "estimate" in s[k]]
        def quantiles(a):
            return np.round(np.percentile(a,[50,90],axis=0),4).tolist() if len(a) else []
        report[k]=dict(returned=len(metrics),counts=passed.sum(axis=0).tolist(),
                       empty=sum(bool(s[k]["false"]) for s in empty),
                       gains=(passed&~ref).sum(axis=0).tolist(),
                       losses=(ref&~passed).sum(axis=0).tolist(),
                       worst_edge_pct=quantiles(sizes.max(axis=1)) if len(sizes) else [],
                       volume_pct=quantiles([e[3] for e in metrics]),
                       range_pct=quantiles(dist),strict=sum(bool(s[k]["tight"]) for s in objects))
        if k!="refine":
            events=[r["info"] for r in rows.values()]
            report[k]["decisions"]=dict(Counter(a[k]["decision"] if k in a else a["reason"]
                                                 for a in events))
            report[k]["extra_ms"]=quantiles([a["setup_ms"]+a[k]["ms"] for a in events if k in a])
    return report


def score(f,pin):
    packet=validate(f,pin)
    import grade
    need(Path(grade.__file__).resolve()==d.DRIVER/"grade.py","wrong_scorer")
    rows=packet["rows"]
    summary=summarize(grade.evaluate(rows,ARMS),rows)
    support=[a["info"]["support"] for a in rows.values() if "support" in a["info"]]
    details={k:sum(v[k] for v in support) for k in ("tiles","checked","persistent","temporal")}
    need(registry.sha(f)==pin and packet["source"]==version(),"mutated")
    result=dict(summary=summary,exposures=216,support=details,source=pin,
                seconds=round(packet["seconds"],2),peak_mib=packet["peak_mib"],authority=False)
    print(json.dumps(result,allow_nan=False))
    registry.write(f.with_suffix(".score.json"),result)


if __name__=="__main__":
    pa=ArgumentParser()
    pa.add_argument("run")
    pa.add_argument("--score")
    args=pa.parse_args()
    budget()
    if args.score:
        score(output(args.run),args.score)
    else:
        freeze(output(args.run))
