"""Post-seal outcome and graph coverage. Never choose new lines from truth."""
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import re

import dev_roll as d
import shape_score as grade
import ridgefit_run as run
import posefit_score as previous


def same_body(a, b):
    """Reindexing for the physical gate must preserve every metric corner."""
    x = d.np.asarray(a["corners"])
    y = d.np.asarray(b["corners"])
    dist = d.np.linalg.norm(x[:, None]-y[None], axis=-1)
    d.require(max(dist.min(0).max(), dist.min(1).max()) < 1.e-6 and
              d.np.allclose(a["dims"], b["dims"], atol=1.e-6), "geometry changed in release")


def audit(data):
    reports = [r["audit"] for r in data.values()]
    traces = [a for a in reports if "graphs" in a]
    fits = [a["fit"] for a in traces if "fit" in a]
    exclusions = Counter()
    for record in traces:
        exclusions.update(record.get("rejected", {}))
    stats = dict(n=len(data), searched=len(traces), left=sum(a["graphs"][0] > 0 for a in traces),
                 right=sum(a["graphs"][1] > 0 for a in traces),
                 both=sum(min(a["graphs"]) > 0 for a in traces),
                 both_closed=sum(min(a["complete"]) > 0 for a in traces),
                 paired=sum(a.get("paired", 0) > 0 for a in traces), solved=len(fits),
                 obscured=sum(a["open_ends"] > 0 for a in fits),
                 numerics=sum("numerical_exception" in a for a in reports), rejected=dict(exclusions),
                 entry=dict(Counter(a["stage"] for a in reports)),
                 extra_ms=d.summary([r["extra_ms"] for r in data.values() if "extra_ms" in r]),
                 shift_px=d.summary([a["old_shift_px"] for a in reports if "old_shift_px" in a]))
    for name in ("end_shift_px", "yaw_sensitivity_rad", "fit_yaw_rad"):
        stats[name] = d.summary([r[name] for r in fits])
    return stats


def main(name, control, scores):
    d.require(re.fullmatch(r"ridgefit_predictions_\d{8}_\d{6}_\d{6}\.json", name), "unexpected file")
    record = d.read(name)
    plan = run.checked(record["plan"])
    data, mode = record["rows"], plan["scope"]
    d.require(record["type"] == "ridgefit_predictions" and run.sha(record["plan"]) == record["plan_sha"]
              and record["scope"] == mode and len(data) == plan["n"]
              and all(record[k] is False for k in ("blind", "hardware", "accuracy_verified", "images"))
              and record["methods"] == plan["methods"] == list(grade.run.METHODS), "unverified solver")
    real = mode == "development"
    d.require(bool(control) == real and bool(scores) == real, "unmatched suite")
    grading = grade.real(data, control, scores) if real else grade.rendered(data, mode)
    rows = []
    for key, role, tier, truth in grading:
        unit = data[key]
        if "dims" in unit["admitted"]:
            d.require("release" in unit["audit"] and unit["audit"]["stage"] == "released",
                      "missing independent physical release")
            same_body(unit["admitted"], unit["diagnostic"])
        parts = {m:grade.item(unit[m], role, tier, truth) for m in run.METHODS}
        rows.append(dict(role=role, tier=tier, source=key, **parts))
    stats = {m:grade.summarize(rows, m) for m in run.METHODS}
    paired = {m:previous.compare(rows, m) for m in run.METHODS[1:]}
    proof = audit(data)
    print("graph audit", proof)
    print("empty", [r["empty"] for r in stats.values()])
    d.require(run.checked(record["plan"]) == plan and len(rows) == len(data), "changed during scoring")
    graders = {p.name:sha256(p.read_bytes()).hexdigest() for p in (
               Path(__file__), Path(grade.__file__), Path(previous.__file__),
               Path(grade.__file__).with_name("shape_bound.py"))}
    d.save("ridgefit_scores", dict(type="ridgefit_post_seal", scope=mode, source=run.sha(name),
           plan_sha=record["plan_sha"], graders=graders, control=run.sha(control) if control else None,
           original_scores=run.sha(scores) if scores else None, audit=proof, paired=paired, summary=stats,
           rows=rows, deployable=False, hardware=False, blind=False))
    d.require(not any(v["empty"]["false"] for v in stats.values()), "false positive")
    d.require(proof["numerics"] == 0, "numerical stability failed")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("name")
    cli.add_argument("--control")
    cli.add_argument("--scores")
    main(**vars(cli.parse_args()))
