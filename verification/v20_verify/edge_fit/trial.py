"""One read of the fixed development samples, two independent 8-frame branches."""
import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ray_band"))
from challenge import ref, budget, require, digest, io, write, hd, peak, perf_counter
from compare import describe
from geometry_v11.v20 import edge_fit

ARMS = ("rebin","local")


def sources():
    return {n:digest(p) for n,p in (("trial",Path(__file__)),
            ("challenge",HERE.parent/"ray_band/challenge.py"),
            ("compare",HERE.parent/"ray_band/compare.py"))}


def prepare(key):
    views = {arm:[] for arm in ARMS}
    trials = {arm:[] for arm in ARMS}
    elapsed = {arm:0. for arm in ARMS}
    tags, cam = [], None
    for i, frames, c, token in ref.inputs(key):
        budget()
        if not tags:
            cam = c
        require(i == len(tags) and token not in tags and cam == c, "slot_integrity")
        tags.append(token)
        start = perf_counter()
        one = edge_fit.refit(frames[:8], c)
        first_ms = (perf_counter()-start)*1000.
        for arm in ARMS:
            start = perf_counter()
            raw = one if arm == "rebin" else edge_fit.local(one)
            if i % 4 == 3:
                trials[arm][-1]["control"] = raw.describe()
                elapsed[arm] = 0.
            else:
                views[arm].append(raw)
                elapsed[arm] += first_ms + (perf_counter()-start)*1000.
                if len(views[arm]) == 3:
                    start = perf_counter()
                    plan = edge_fit.freeze(views[arm], confirmed=True, same_support=True)
                    elapsed[arm] += (perf_counter()-start)*1000.
                    trials[arm].append(dict(frozen=plan.payload.decode(),digest=plan.digest,
                                            fit_ms=round(elapsed[arm],2)))
                    views[arm].clear()
            del raw
        del frames, one
    require(len(tags)==(4 if key=="shift_walk" else 12) and all(
        len(trials[arm])*4 == len(tags) and not views[arm] for arm in ARMS), "incomplete")
    return {arm:dict(suite=key, source=ref.SUITES[key], slots=tags, cam=cam,
                     groups=trials[arm]) for arm in ARMS}


def dest(arm,run):
    return ref.mobile.dest("prediction_"+arm+run)


def predict(run):
    ref.isolated()
    original, scripts = ref.sources(), sources()
    require(all(not dest(a,run).exists() for a in ARMS),"already_sealed")
    rows = [prepare(k) for k in ref.SUITES]
    for pair in rows:
        for row in pair.values():
            budget()
            ref.evaluate(row)
    ref.isolated()
    require(original==ref.sources() and scripts==sources(),"changed_sources")
    for arm in ARMS:
        folder = dest(arm,run)
        folder.mkdir()
        index = dict(synthetic=True,physical=False,blind=False,suites=ref.SUITES,
                     versions=original,arm=arm,scripts=scripts,trials=[],peak_mib=peak())
        for pair in rows:
            row = pair[arm]
            header = {k:v for k,v in row.items() if k!="groups"}
            for i,g in enumerate(row["groups"]):
                path = folder/f"{row['suite']}_{i}.json"
                text = json.dumps(hd._plain(dict(index=i, **header, **g)),sort_keys=True,
                                  separators=(",",":"),allow_nan=False)
                require(len(text)<260000,"metadata_limit")
                write(path,text)
                index["trials"].append([path.name, digest(path)])
        write(folder/"manifest.json",io.text(index))
        print("SEALED",arm,digest(folder/"manifest.json"),peak(),"MiB",flush=True)


def grade(run, seals):
    import assess
    bundles = {}
    for arm, seal in zip(ARMS,seals,strict=True):
        budget()
        folder = dest(arm,run)
        require(not (folder/"diagnostics.json").exists(),"already_graded")
        bundles[arm] = assess.read_bundle(folder,seal)
        source = io.read(folder/"manifest.json")
        require(source["arm"]==arm and source["scripts"]==sources(), "version")
    for k, row in bundles[ARMS[0]].items():
        other = bundles[ARMS[1]][k]
        require(all(row[0][s]==other[0][s] for s in ("cam","slots","source")), "unpaired")
    for arm, seal in zip(ARMS,seals,strict=True):
        results = {}
        folder = dest(arm,run)
        for suite in ref.SUITES:
            labels = assess.schedule(suite)
            for key, trial in bundles[arm].items():
                if key[0] == suite:
                    results[f"{suite}_{key[1]}"] = assess.evaluate(*trial,labels)
        require(digest(folder/"manifest.json")==seal and len(results)==7,"changed_trial")
        record = dict(input=seal,diagnostic_only=True,results=results,peak_mib=peak())
        path = folder/"diagnostics.json"
        write(path,io.text(hd._plain(record)))
        print("SCORE",arm,digest(path),peak(),"MiB",describe(results))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("--score",nargs=2,metavar=("REBIN_SHA","LOCAL_SHA"))
    args = p.parse_args()
    if args.score:
        grade(args.run,args.score)
    else:
        predict(args.run)
