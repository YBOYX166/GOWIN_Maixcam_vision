"""One-pass VGA development diagnostic for incomplete contour evidence."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
import sys
from time import perf_counter

import center_fit as ref
from center_fit import (req, room, directory, sha, d, np, info, write, observations,
                        PREVIOUS, ungraded, relocate)
from geometry_v11.v20.continuity import flanks
from geometry_v11.v20 import wire

ARMS = ("refine", "flanks", "moved")


def binding():
    added = (Path(__file__), Path(flanks.__file__), Path(wire.__file__))
    return {**ref.bindings(), **{p.relative_to(d.ROOT).as_posix():sha(p) for p in added}}


def solve(run):
    room()
    dest = directory(run)
    req(not dest.exists() and ungraded() and np.__version__ == "2.0.2", "prediction_only")
    checks = binding()
    prior, _, camera = info.previous(*PREVIOUS)
    rows, durations = {}, []
    for uid, frames, cam in observations.samples():
        room()
        req(uid in prior and uid not in rows and camera == cam, "wrong_exposure")
        base = prior[uid]
        start = perf_counter()
        test = flanks.analyze(frames, cam, base if "dims" in base else None)
        durations.append(1000.*(perf_counter()-start))
        req(not test["metric_authorized"] and test["diagnostic_only"], "unauthorized")
        answer = test["model"] or dict(reason=test["reason"])
        rows[uid] = dict(refine=base, flanks=answer, moved=relocate(base,answer,cam),
                         diagnostic=info.tr.clean(test["trace"]))
        del frames
    peak = room()
    req(len(rows)==len(prior)==27 and set(rows)==set(prior) and ungraded()
        and binding()==checks and peak<225, "incomplete_or_modified")
    print("peak_mib", peak, "reasons", Counter(r["flanks"].get("reason","supported")
                                               for r in rows.values()))
    dest.mkdir(exist_ok=False, parents=True)
    write(dest/"predictions.json", dict(experiment="e97_partial",rows=rows,bindings=checks,
          arms=ARMS,prior=PREVIOUS,eligible=False,blind=False,pairs=216,
          peak_mib=peak,ms=d.summary(durations)))


def check(run, digest):
    room()
    req(sys.flags.no_user_site and ungraded() and np.__version__=="1.26.4", "isolate_score")
    p = directory(run)/"predictions.json"
    receipt = p.with_suffix(".sha256")
    req(p.resolve()==p and receipt.resolve()==receipt
        and sha(p)==digest==receipt.read_text("ascii").strip(), "unknown_prediction")
    doc = json.loads(p.read_bytes())
    req(doc["experiment"]=="e97_partial" and not doc["eligible"] and not doc["blind"]
        and doc["prior"]==list(PREVIOUS) and doc["bindings"]==binding()
        and doc["arms"]==list(ARMS) and doc["pairs"]==216, "different_protocol")
    prior, _, camera = info.previous(*PREVIOUS)
    rows = doc["rows"]
    req(len(rows)==27 and set(rows)==set(prior), "roster")
    for uid, row in rows.items():
        a,b,c = [row[k] for k in ARMS]
        req(prior[uid]==a and ("dims" in a or "dims" not in b), "wrong_base")
        for k in ARMS:
            info.tr.shape(row[k],camera)
        other = relocate(a,b,camera)
        req(set(c)==set(other) and c.get("reason")==other.get("reason"), "state")
        if "dims" in c:
            req(np.allclose(c["corners"],other["corners"],rtol=0.,atol=1.e-6)
                and np.allclose(c["xyz"],b["xyz"],rtol=0.,atol=1.e-6), "translation")
    req(sha(p)==digest and ungraded(), "inconsistent")
    import grade
    req(Path(grade.__file__).resolve()==d.DRIVER/"grade.py", "grader")
    scored = grade.evaluate(rows,ARMS)
    from field_lab_score import LIMITS
    boxes = [r for r in scored if r["role"]!="empty"]
    measured = [r for r in boxes if r["role"]=="measured"]
    common = [r for r in boxes if "estimate" in r["flanks"]]
    def tally(k,subset):
        modelled = [r for r in subset if "estimate" in r[k]]
        size_pass = [r for r in subset if r[k]["pass_sides"]]
        def volume(r):
            return abs(1.-np.prod(np.array(r[k]["estimate"][:3])/r[k]["truth"][:3]))*100.
        with_r = [r for r in modelled if r["role"]=="measured"]
        return dict(total=len(subset),models=len(modelled),sides=len(size_pass),
            four=sum(int(volume(r)<LIMITS[r["tier"]]) for r in size_pass),
            measured=len(with_r),five=sum(int(r[k]["pass_all"]) for r in with_r),
            matched_range=sum(int(r[k]["rel_pct"][-1]<r[k]["limit_pct"]) for r in with_r),
            median_range_pct=(float(np.median([r[k]["rel_pct"][-1] for r in with_r]))
                              if len(with_r)>=3 else None))
    req((len(boxes),len(measured),len(scored))==(21,10,27), "denominator")
    result = {k:dict(all=tally(k,boxes), common=tally(k,common),
                     false=sum(int(r[k]["false"]) for r in scored if r["role"]=="empty"))
              for k in ARMS}
    print(json.dumps(result,allow_nan=False))
    write(p.with_name("summary.json"),dict(scores=result,peak_mib=room(),
          prediction=digest,eligible=False,blind=False))


if __name__=="__main__":
    ap=ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--grade")
    args=ap.parse_args()
    if args.grade:
        check(args.run,args.grade)
    else:
        solve(args.run)
