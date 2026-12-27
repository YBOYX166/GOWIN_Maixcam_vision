"""Paired, seal-before-score experiment on the three HD development suites.

No selectable input directory. All 8-shot predictions and 3-frame controls
are fixed before either arm can open the synthetic scoring schedule.
"""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "constrained"))
import predict as ref
from predict import digest, require, io, hd, write, peak
from geometry_v11.v20 import ray_band

ARMS = {"hgt":ray_band.height_only, "ray":ray_band.prepare}


def budget():
    require(ref.psutil.virtual_memory().available > 2600*1024**2, "system_memory")
    peak()


def collect(suite, acquire):
    visits, groups, tags = [], [], []
    cam = None
    elapsed = 0.
    for i, frames, c, tag in ref.inputs(suite):
        budget()
        if cam is None:
            cam = c
        require(i == len(tags) and tag not in tags and c == cam, "slot_integrity")
        tags.append(tag)
        start = perf_counter()
        view = acquire(frames[:8], c)
        if i % 4 == 3:
            groups[-1]["control"] = view.describe()
            elapsed = 0.
        else:
            visits.append(view)
            elapsed += perf_counter()-start
            if len(visits) == 3:
                start = perf_counter()
                plan = ray_band.freeze(visits, confirmed=True, same_support=True, ablate=True)
                elapsed += perf_counter()-start
                groups.append(dict(frozen=plan.payload.decode(), digest=plan.digest,
                                   fit_ms=round(elapsed*1000., 2)))
                visits.clear()
        del frames, view
    require(len(tags) == (4 if suite == "shift_walk" else 12)
            and not visits and len(groups)*4 == len(tags), "incomplete")
    return dict(suite=suite, source=ref.SUITES[suite], slots=tags, cam=cam, groups=groups)


def folder(arm, run):
    return ref.mobile.dest("prediction_"+arm+run)


def predict(run):
    ref.isolated()
    versions = ref.sources()
    script = digest(Path(__file__))
    require(all(not folder(a,run).exists() for a in ARMS), "fresh_prediction_required")
    for arm, method in ARMS.items():
        rows = [collect(key, method) for key in ref.SUITES]
        for row in rows:
            budget()
            ref.evaluate(row)
        ref.isolated()
        require(versions == ref.sources() and script == digest(Path(__file__)), "source_changed")
        dest = folder(arm,run)
        dest.mkdir()
        index = dict(synthetic=True, physical=False, blind=False, suites=ref.SUITES,
                     versions=versions, arm=arm, script=script, trials=[], peak_mib=peak())
        for row in rows:
            header = {k:v for k,v in row.items() if k != "groups"}
            for i, group in enumerate(row["groups"]):
                path = dest / f"{row['suite']}_{i}.json"
                data = json.dumps(hd._plain(dict(index=i, **header, **group)),
                                  sort_keys=True, separators=(",", ":"), allow_nan=False)
                require(len(data) < 260000, "metadata_limit")
                write(path, data)
                index["trials"].append([path.name, digest(path)])
        write(dest/"manifest.json", io.text(index))
        print("SEALED", arm, digest(dest/"manifest.json"), peak(), "MiB", flush=True)


def score(run, seals):
    import assess
    bundles = {}
    for arm, seal in zip(ARMS, seals, strict=True):
        dest = folder(arm, run)
        require(not (dest/"diagnostics.json").exists(), "already_assessed")
        budget()
        rows = assess.read_bundle(dest,seal)
        index = io.read(dest/"manifest.json")
        require(index["arm"] == arm and index["script"] == digest(Path(__file__)), "version")
        bundles[arm] = rows
    for k, row in bundles["hgt"].items():
        alt = bundles["ray"][k]
        require(all(row[0][s] == alt[0][s] for s in ("cam","slots","source")), "unpaired")
    for arm, seal in zip(ARMS, seals, strict=True):
        dest = folder(arm, run)
        results = {}
        for suite in ref.SUITES:
            labels = assess.schedule(suite)
            for key, trial in bundles[arm].items():
                if key[0] == suite:
                    results[f"{suite}_{key[1]}"] = assess.evaluate(*trial,labels)
        require(digest(dest/"manifest.json") == seal and len(results)==7, "changed_trial")
        record = dict(input=seal, diagnostic_only=True, results=results, peak_mib=peak())
        path = dest/"diagnostics.json"
        write(path, io.text(hd._plain(record)))
        print("SCORE", arm, digest(path), peak(), "MiB")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("--score", nargs=2, metavar=("HEIGHT_SHA", "RAY_SHA"))
    args = p.parse_args()
    if args.score:
        score(args.run, args.score)
    else:
        predict(args.run)
