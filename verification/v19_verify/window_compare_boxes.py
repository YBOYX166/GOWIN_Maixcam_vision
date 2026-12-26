"""Window response to a metric cuboid. One complete development roll, no grader."""
from collections import Counter
from dataclasses import replace
from pathlib import Path
import sys

import dev_roll as d
import precision_benchmark as control
import window_constraint_study as correction
from geometry_v11 import measure
from geometry_v11.joint import current
from geometry_v11.optics import native
from geometry_v11.quality import solid_evidence, visibility
from geometry_v11.v19 import acquire, discover_compact

METHODS = ("refine", *correction.MODES)


def sources():
    return control.source() | d.version(Path(__file__).resolve(), *(
        Path(m.__file__).resolve() for m in (correction, correction.z, control)))


def install(frames, seed, proposal):
    # Independent installation, identical even for the reverse-direction control.
    ev, chart = seed.evidence, seed.chart
    trace = dict(seed.trace)
    if seed.zones is not None:
        seed.zones.disjoint(proposal)
    engine = current.Refit(chart, ev.eyes, *ev.observed, proposal)
    visibility.check(frames, chart.cam, proposal)
    solid_evidence.check(proposal, chart.cam, ev.eyes, ev.observed, refit=engine)
    acquire.half_check(trace, ev, engine, review=True)
    if trace.get("source") == "measured_compact":
        discover_compact.recheck(proposal, chart, ev, frames)
    updated = replace(seed, proposal=proposal, engine=engine, trace=trace)
    acquire.Confirm(updated, frames[-1], None)


def validate(row):
    d.require(set(row) == set(METHODS) | {"audit"}, "missing method")
    audit = row["audit"]
    if "cold_refusal" in audit:
        d.require(all(row[m] == {"reason": audit["cold_refusal"]} for m in METHODS),
                  "changed upstream refusal")
        return
    for name in METHODS:
        item = row[name]
        if name != "refine":
            trial = audit[name]
            d.require(trial["mode"] == name and trial["diagnostic_only"] is True, "bad arm")
            if not trial["applied"]:
                d.require(item == row["refine"], "changed without independent support")
            elif trial.get("veto"):
                d.require(item == {"reason": trial["veto"]}, "veto removed")
                continue
            else:
                d.require(trial["installed"] is True and trial["moved"] > 0, "unchecked change")
        d.require(item.get("accuracy_verified") is False and "dims" in item
                  and len(item.get("corners", [])) == 8 and "reason" not in item, "not a proposal")


def predict(frames, cam):
    d.require(len(frames) == 8 and all(not q.flags.writeable for q in frames)
              and set(cam) == {"fx","fy","cx","cy","baseline_mm","d_cx"}, "wrong input")
    try:
        cold = acquire.cold(frames, dict(cam), trace={}, uprights=False, temporal_guard=True)
        reviewed = acquire.reviewed(cold, frames, "refine")
        acquire.Confirm(reviewed, frames[-1], None)
    except measure.NUMERIC as error:
        reason = str(error)[:72]
        return {key: dict(reason=reason) for key in METHODS} | {"audit": dict(cold_refusal=reason)}
    record = dict(refine=reviewed.proposal, audit={})
    for mode in correction.MODES:
        change, log = correction.propose(frames, reviewed, mode=mode)
        if not log["applied"]:
            d.require(change is reviewed.proposal, "unverified substitution")
        else:
            d.require(change is not reviewed.proposal, "shared mutation")
            try:
                install(frames, reviewed, change)
            except measure.NUMERIC as exc:
                log["veto"] = str(exc)[:72]
                change = dict(reason=log["veto"])
            else:
                log["installed"] = True
        record[mode] = change
        record["audit"][mode] = log
    for mode in ("gradient", "window"):
        a, b = (record["audit"][v] for v in (mode, "reverse_"+mode))
        d.require(a["applied"] == b["applied"] and a.get("moved") == b.get("moved"),
                  "counterfactual did not receive equal evidence")
    return record


def main():
    d.require(native.connect(), "missing native library")
    before = sources()
    results = {}
    for token, frames, cam in control.samples():
        d.require(token not in results and not {"grade","joint_score"}.intersection(sys.modules),
                  "invalid roll")
        row = predict(frames, cam)
        validate(row)
        results[token] = row
        if len(results) % 9 == 0:
            print("completed", len(results), flush=True)
    d.require(len(results) == 27 and before == sources() and
              not {"grade","joint_score"}.intersection(sys.modules), "unsealed")
    for name in correction.MODES:
        print(name, Counter(row["audit"].get(name, {}).get("reason","cold_refusal")
                            for row in results.values()))
    d.save("window_predictions", dict(type="window_dev", development_only=True, blind=False,
           temporal_guard=True, board=False, accuracy_verified=False, rows=results,
           source=before, methods=list(METHODS)))


if __name__ == "__main__":
    main()
