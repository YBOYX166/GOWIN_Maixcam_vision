"""Post-seal score for the independent photometric pose fit. No model import by inference."""
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import re

import dev_roll as d
import shape_score as grade
import posefit_run as run


def compare(rows, method):
    """Keep missing decisions in overall counts and report common output separately."""
    out = {}
    for role in ("analytic", "measured", "earlier"):
        group = [x for x in rows if x["role"] == role]
        if not group:
            continue
        both = [x for x in group if all("signed_pct" in x[k] for k in ("refine", method))]
        stats = dict(n=len(group), common=len(both))
        for name in ("sides", "all5"):
            if name == "all5" and role == "earlier":
                continue
            def tally(pairs):
                a = sum(x["refine"][name] for x in pairs)
                b = sum(x[method][name] for x in pairs)
                keep = sum(x["refine"][name] and x[method][name] for x in pairs)
                return dict(retained=keep, gained=b-keep, lost=a-keep)
            stats[name] = dict(overall=tally(group), paired=tally(both))
        for name in ("refine", method):
            error = [abs(row[name]["signed_pct"]) for row in both]
            stats[name] = d.np.percentile(error, [50, 90], axis=0).round(4).tolist() if error else []
        out[role] = stats
        print("paired", method, role, stats, flush=True)
    return out


def audit(data):
    reports = [r["audit"] for r in data.values()]
    fitted = [a for a in reports if "fit" in a]
    check = dict(n=len(data), solved=len(fitted),
                 numerics=sum("numerical_exception" in a for a in reports),
                 stage=dict(Counter(a["stage"] for a in reports)),
                 extra_ms=d.summary([r["extra_ms"] for r in data.values() if "extra_ms" in r]))
    for name in ("setup_ms", "fit_ms", "cross_ms", "anchor_min_mm", "foot_move_mm", "tilt_from_floor_deg"):
        check[name] = d.summary([a[name] for a in reports if name in a])
    for key in ("steps", "displacement_px", "normal_condition"):
        check[key] = d.summary([a["fit"][key] for a in fitted])
    for a in fitted:
        d.require(a["fit"]["before"] >= a["fit"]["after"], "nonmonotone fit")
    return check


def main(name, control, scores):
    d.require(re.fullmatch(r"posefit_predictions_\d{8}_\d{6}_\d{6}\.json", name), "unexpected file")
    record = d.read(name)
    plan = run.checked(record["plan"])
    data, mode = record["rows"], plan["scope"]
    d.require(record["type"] == "posefit_predictions" and run.sha(record["plan"]) == record["plan_sha"]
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
            grade.matched(unit["admitted"], unit["diagnostic"])
        parts = {m:grade.item(unit[m], role, tier, truth) for m in run.METHODS}
        rows.append(dict(role=role, tier=tier, source=key, **parts))
    stats = {m:grade.summarize(rows, m) for m in run.METHODS}
    paired = {m:compare(rows, m) for m in run.METHODS[1:]}
    proof = audit(data)
    print("numerical audit", proof)
    print("empty", [r["empty"] for r in stats.values()])
    d.require(run.checked(record["plan"]) == plan and len(rows) == len(data), "changed during scoring")
    graders = {p.name:sha256(p.read_bytes()).hexdigest() for p in (
               Path(__file__), Path(grade.__file__), Path(grade.__file__).with_name("shape_bound.py"))}
    d.save("posefit_scores", dict(type="posefit_post_seal", scope=mode, source=run.sha(name),
           plan_sha=record["plan_sha"], graders=graders, control=run.sha(control) if control else None,
           original_scores=run.sha(scores) if scores else None, audit=proof, paired=paired, summary=stats,
           rows=rows, deployable=False, hardware=False, blind=False))
    d.require(not any(v["empty"]["false"] for v in stats.values()), "false positive")
    d.require(proof["numerics"] == 0 and proof["solved"] > 0, "numerical stability failed")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("name")
    cli.add_argument("--control")
    cli.add_argument("--scores")
    main(**vars(cli.parse_args()))
