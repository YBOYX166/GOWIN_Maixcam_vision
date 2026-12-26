"""Independent E97 first-model experiment, offline development bursts only.

Run once to seal all three predictions. In a separate process run
--grade boundary_predictions_*.json with the exact basename printed by
predict. Labels are loaded only by the latter command, after seal checks.
Neither branch supplies a prior or a fallback to the other branch.
"""
from argparse import ArgumentParser
from collections import Counter
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import dev_roll as d
import precision_benchmark as base
import boundary_solve as boundary
from geometry_v11 import measure
from geometry_v11.optics import native
from geometry_v11.v19 import acquire, cold_kernel

METHODS = ("refine", "boundary_seed", "boundary_refine")
FLAGS = dict(board=False, development_only=True, blind=False, accuracy_verified=False)


def sources():
    files = [Path(__file__), Path(base.__file__), Path(boundary.__file__), native.SO, native.TAG,
             d.ROOT/"software/host_pc/udp_contest_v9.py"]
    files.extend(d.ROOT/"verification/v11_verify"/name
                 for name in ("field_receipts.py", "live_binding.py"))
    if cold_kernel.library() is not None:
        files.extend(cold_kernel.paths())
    return d.version(*files)


def _review(seed, frames):
    state = replace(seed, trace=dict(seed.trace))
    reviewed = acquire.reviewed(state, frames, "refine")
    return dict(reviewed.proposal, decision=reviewed.trace["review"])


def solve(frames, cam):
    # A reference refusal cannot skip the experiment, or vice versa.
    before = d.digest(frames)
    start = perf_counter()
    try:
        standard = _review(acquire.cold(frames, dict(cam), trace={}, uprights=False), frames)
    except measure.NUMERIC as err:
        standard = dict(reason=boundary.reason(err))
    elapsed = 1000.*(perf_counter()-start)
    d.require(before == d.digest(frames), "mutated reference burst")
    out = dict(refine=dict(standard, elapsed_ms=elapsed))
    start = perf_counter()
    trace = {}
    try:
        alt = boundary.cold(frames, dict(cam), trace=trace)
        out["boundary_seed"] = dict(alt.proposal, decision="seed",
                                    elapsed_ms=1000.*(perf_counter()-start))
        out["boundary_refine"] = _review(alt, frames)
    except measure.NUMERIC as err:
        reason = boundary.reason(err)
        out.setdefault("boundary_seed", dict(reason=reason, elapsed_ms=1000.*(perf_counter()-start)))
        out["boundary_refine"] = dict(reason=reason)
    out["boundary_refine"]["elapsed_ms"] = 1000.*(perf_counter()-start)
    d.require(before == d.digest(frames), "mutated comparison burst")
    return out, trace


def predict():
    d.require(native.connect(), "native optics unavailable")
    identity = sources()
    rows, trace = {}, {}
    for key, frames, cam in base.samples():
        d.require(key not in rows and len(frames) == 8 and d.digest(frames) == key, "invalid group")
        rows[key], trace[key] = solve(frames, cam)
    d.require(len(rows) == 27 and identity == sources(), "incorrect dev set or changed version")
    for name in METHODS:
        print(name, "decisions", dict(Counter(row[name].get("reason", "accepted") for row in rows.values())))
        print("cold total ms p50/p90/p95/max incl refusals",
              d.summary([row[name]["elapsed_ms"] for row in rows.values()]))
    print("candidate outcomes", dict(Counter(c.get("reason", "witnessed")
          for group in trace.values() for c in group.get("candidates", []))))
    d.save("boundary_predictions", dict(type="boundary_predictions", methods=METHODS, source=identity,
                                        rows=rows, trace=trace, **FLAGS))


def grade_issued(seal, details=False):
    p = d.read(seal)
    d.require(p.get("type") == "boundary_predictions" and p["methods"] == list(METHODS)
              and all(p.get(k) is v for k, v in FLAGS.items())
              and len(p["trace"]) == len(p["rows"]) == 27 and p["trace"].keys() == p["rows"].keys()
              and all(set(v) == set(METHODS) for v in p["rows"].values())
              and sources() == p["source"], "wrong prediction or version")
    import grade
    records = grade.evaluate(p["rows"], METHODS)
    scores = grade.report(records, METHODS, details=details)
    changes = {}
    for method in METHODS[1:]:
        for group in ("earlier", "measured"):
            for metric in (("pass_sides", "pass_all") if group == "measured" else ("pass_sides",)):
                tally = Counter()
                for row in records:
                    if row["role"] == group:
                        a = bool(row["refine"][metric])
                        b = bool(row[method][metric])
                        tally[("both_fail", "gain", "loss", "both_pass")[2*int(a)+int(b)]] += 1
                changes["/".join((method, group, metric))] = dict(tally)
    print("paired transitions", changes)
    d.require(sources() == p["source"], "mixed evaluation source")
    d.save("boundary_scores", dict(type="boundary_scores",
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
