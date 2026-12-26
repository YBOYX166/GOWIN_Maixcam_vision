"""Seal edge recovery on every public E97 development burst before grading.

python -s -B verification/v19_verify/recover_edge_compare.py
python -s -B verification/v19_verify/recover_edge_compare.py --grade SEALED_NAME.json --details

No live source, reference archive, blind split or label-conditioned fusion.
"""
from argparse import ArgumentParser
from collections import Counter
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import dev_roll as d
import precision_benchmark as base
import recover_edge as edge
from geometry_v11 import measure
from geometry_v11.optics import native
from geometry_v11.v19 import acquire, cold_kernel

METHODS = ("refine", "edge_luma", "edge_joint")
FLAGS = dict(board=False, development_only=True, blind=False, accuracy_verified=False)


def sources():
    files = [Path(__file__), Path(base.__file__), Path(edge.__file__), native.SO, native.TAG,
             d.ROOT/"software/host_pc/udp_contest_v9.py"]
    files.extend(d.ROOT/"verification/v11_verify"/name
                 for name in ("field_receipts.py", "live_binding.py"))
    if cold_kernel.library() is not None:
        files.extend(cold_kernel.paths())
    return d.version(*files)


def solve(frames, cam):
    start = perf_counter()
    trace = {}
    try:
        initial = acquire.cold(frames, dict(cam), trace={}, uprights=False)
        state = replace(initial, trace=dict(initial.trace))
        standard = acquire.reviewed(state, frames, "refine")
        baseline = dict(standard.proposal, decision=standard.trace["review"])
    except measure.NUMERIC as exc:
        issue = edge.reason(exc)
        for name in METHODS[1:]:
            trace[name] = dict(applied=False, reason="original_"+issue)
        trace["baseline_ms"] = 1000.*(perf_counter()-start)
        return {name: dict(reason=issue) for name in METHODS}, trace
    trace["baseline_ms"] = 1000.*(perf_counter()-start)
    start = perf_counter()
    rows = dict(refine=baseline)
    try:
        obs = edge.collect(standard, frames)
    except measure.NUMERIC as exc:
        trace["collection_ms"] = 1000.*(perf_counter()-start)
        for name in METHODS[1:]:
            rows[name] = dict(baseline)
            trace[name] = dict(applied=False, reason=edge.reason(exc))
        return rows, trace
    trace["collection_ms"] = 1000.*(perf_counter()-start)
    for name in METHODS[1:]:
        start = perf_counter()
        issued = edge.install(initial, standard, frames, obs, joint=(name == "edge_joint"))
        record = issued.trace["recover_edge"]
        if record["applied"]:
            rows[name] = dict(issued.proposal, decision=name)
        else:
            d.require(issued.proposal is standard.proposal, "changed withheld baseline")
            rows[name] = dict(baseline)
        trace[name] = dict(record, solve_ms=1000.*(perf_counter()-start))
    return rows, trace


def predict():
    d.require(native.connect(), "native optics unavailable")
    identity = sources()
    rows, trace = {}, {}
    for key, frames, cam in base.samples():
        d.require(key not in rows and len(frames) == 8 and d.digest(frames) == key, "invalid group")
        rows[key], trace[key] = solve(frames, cam)
        d.require(key == d.digest(frames), "mutated sample")
    d.require(len(rows) == 27 and identity == sources(), "incorrect dev set or changed version")
    print("reference total ms including refusals p50/p90/p95/max",
          d.summary([t["baseline_ms"] for t in trace.values()]))
    for method in METHODS[1:]:
        print(method, "decisions", dict(Counter(t[method].get("reason", "applied")
                                                for t in trace.values())))
        print(method, "additional ms on reviewed solids p50/p90/p95/max",
              d.summary([t["collection_ms"]+t[method].get("solve_ms", 0.)
                         for t in trace.values() if "collection_ms" in t]))
    d.save("recover_edge_predictions", dict(type="recover_edge_predictions", methods=METHODS,
           source=identity, rows=rows, trace=trace, **FLAGS))


def grade_issued(seal, details=False):
    p = d.read(seal)
    d.require(p.get("type") == "recover_edge_predictions" and p["methods"] == list(METHODS)
              and all(p.get(k) is v for k, v in FLAGS.items())
              and len(p["trace"]) == len(p["rows"]) == 27 and p["trace"].keys() == p["rows"].keys()
              and all(set(v) == set(METHODS) for v in p["rows"].values())
              and sources() == p["source"], "wrong prediction or version")
    for key, row in p["rows"].items():
        for method in METHODS[1:]:
            if not p["trace"][key][method]["applied"]:
                d.require(row[method] == row["refine"], "changed withheld baseline")
            else:
                d.require("dims" in row["refine"] and "dims" in row[method]
                          and row[method]["decision"] == method, "missing verified solid")
    import grade
    records = grade.evaluate(p["rows"], METHODS)
    scores = grade.report(records, METHODS, details=details)
    changes = {}
    for method in METHODS[1:]:
        for role in ("earlier", "measured"):
            group = [r for r in records if r["role"] == role]
            active = [r for r in group if p["trace"][r["source"]][method]["applied"]]
            changes[method+"/"+role+"/applied"] = len(active)
            for metric in (("pass_sides", "pass_all") if role == "measured" else ("pass_sides",)):
                tally = Counter()
                for row in group:
                    a = bool(row["refine"][metric])
                    b = bool(row[method][metric])
                    tally[("both_fail", "gain", "loss", "both_pass")[2*int(a)+int(b)]] += 1
                changes["/".join((method, role, metric))] = dict(tally)
    print("paired transitions", changes)
    d.require(sources() == p["source"], "mixed evaluation source")
    d.save("recover_edge_scores", dict(type="recover_edge_scores",
           prediction=sha256(d.path(seal).read_bytes()).hexdigest(),
           grader=sha256(Path(grade.__file__).read_bytes()).hexdigest(),
           rows=records, summary=scores, changes=changes, **FLAGS))
    d.require(not any(a["false"] for a in scores.values()), "false empty model")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--grade", metavar="SEALED_DEV_PREDICTIONS")
    parser.add_argument("--details", action="store_true")
    args = parser.parse_args()
    if args.grade:
        grade_issued(args.grade, args.details)
    else:
        d.require(not args.details, "details belong to grading")
        predict()
