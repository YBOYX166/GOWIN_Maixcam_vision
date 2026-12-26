"""Dev-only E97 comparison with separate prediction and label-reading commands.

No live source and no blind directory. Each caller sees the same initial solid,
exposures and calibrated camera. No trial is chosen by a per-case oracle.
"""
from argparse import ArgumentParser
from collections import Counter
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import dev_roll as d
import precision_benchmark as base
import metric_alternative as alt
from geometry_v11 import measure
from geometry_v11.optics import native
from geometry_v11.v19 import acquire, cold_kernel

METHODS = ("refine", "free_axis")
FLAGS = dict(board=False, development_only=True, blind=False, accuracy_verified=False)


def sources():
    files = [Path(__file__), Path(base.__file__), Path(alt.__file__), native.SO, native.TAG,
             d.ROOT/"software/host_pc/udp_contest_v9.py"]
    if cold_kernel.library() is not None:
        files.extend(cold_kernel.paths())
    return d.version(*files)


def solve(frames, cam):
    try:
        initial = acquire.cold(frames, cam, trace={}, uprights=False)
        start = perf_counter()
        state = replace(initial, trace=dict(initial.trace))
        original = acquire.reviewed(state, frames, "refine")
        elapsed = 1000.*(perf_counter()-start)
    except measure.NUMERIC as err:
        cause = str(err)[:72]
        return {name: dict(reason=cause) for name in METHODS}, dict(reason="baseline_"+cause)
    out = {"refine": dict(original.proposal, decision=original.trace["review"], elapsed_ms=elapsed)}
    start = perf_counter()
    try:
        proposal = alt.install(initial, original, frames)
        diag = dict(proposal.trace["metric_alternative"])
        out["free_axis"] = dict(proposal.proposal, decision=proposal.trace["review"])
    except measure.NUMERIC as err:
        # An installation veto is counted. Do not retry on different fields.
        diag = dict(applied=False, reason="veto_"+str(err)[:72])
        out["free_axis"] = dict(reason=str(err)[:72])
    diag["extra_ms"] = 1000.*(perf_counter()-start)
    return out, diag


def predict():
    d.require(native.connect(), "native optics unavailable")
    identity = sources()
    rows, trace = {}, {}
    for key, frames, cam in base.samples():
        d.require(key not in rows and len(frames) == 8 and d.digest(frames) == key, "invalid group")
        rows[key], trace[key] = solve(frames, cam)
        d.require(key == d.digest(frames), "mutated sample")
    d.require(len(rows) == 27 and identity == sources(), "incorrect dev set or changed version")
    print("decisions", Counter(v.get("reason","applied") for v in trace.values()))
    ms = [x["extra_ms"] for x in trace.values() if "extra_ms" in x]
    print("additional time ms p50/p90/p95/max", d.summary(ms) if ms else "none")
    d.save("axis_predictions", dict(type="axis_predictions", methods=METHODS, source=identity,
                                    rows=rows, trace=trace, **FLAGS))


def grade_issued(seal, details=False):
    p = d.read(seal)
    d.require(p.get("type") == "axis_predictions" and p["methods"] == list(METHODS)
              and all(p.get(k) is v for k,v in FLAGS.items())
              and len(p["trace"]) == len(p["rows"]) == 27 and p["trace"].keys() == p["rows"].keys()
              and sources() == p["source"], "wrong prediction or version")
    import grade
    records = grade.evaluate(p["rows"], METHODS)
    scores = grade.report(records, METHODS, details=details)
    changes = Counter()
    for r in records:
        name = r["source"]
        applied = p["trace"][name].get("applied", False)
        left, right = (r[k] for k in METHODS)
        if not applied and ("rel_pct" in right or "false" in right):
            d.require(left == right, "unauthorized change")
        if applied and r["role"] != "empty":
            d.require("rel_pct" in left and "rel_pct" in right, "unscored update")
            changes[r["role"]] += 1
            print("new rigid solve", r["role"], "worst side %",
                  round(max(left["rel_pct"][:3]),3), "->", round(max(right["rel_pct"][:3]),3))
    print("accepted changes", dict(changes))
    d.require(sources() == p["source"], "mixed evaluation source")
    d.save("axis_scores", dict(type="axis_scores", prediction=sha256(d.path(seal).read_bytes()).hexdigest(),
                              grader=sha256(Path(grade.__file__).read_bytes()).hexdigest(),
                              rows=records, summary=scores, changes=changes, **FLAGS))
    d.require(not any(a["false"] for a in scores.values()), "false empty model")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--grade", metavar="SEALED_DEV_PREDICTIONS")
    parser.add_argument("--details",action="store_true")
    args = parser.parse_args()
    if args.grade:
        grade_issued(args.grade,args.details)
    else:
        predict()
