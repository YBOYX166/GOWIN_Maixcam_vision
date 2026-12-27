"""A separate post-seal development grader. No individual record printing."""
from argparse import ArgumentParser
from pathlib import Path
import sys

from predict_rim import d, sha, info, version, PREVIOUS, ARMS


def residual_sensitivity(baseline, rows):
    summary = {}
    for wall, key in ((True, "wall"), (False, "contact")):
        tests = [[vote["offset_test"] for vote in rows[item["source"]]["diagnostic"].get("evidence", [])
                  if vote["wall"] is wall] for item in baseline]
        test_count = [t["feasible_offsets"] for group in tests for t in group]
        result = dict(votes_supporting_0_1_2_offsets=[test_count.count(k) for k in range(3)])
        for field in ("delta_range_mm", "delta_height_mm", "delta_span_mm"):
            # Per burst, take the largest change among the fully tested direct
            # measurements. Do not confuse diagnostics with final estimates.
            values = [max(g) for group in tests
                      if (g := [t[field] for t in group if t["feasible_offsets"] == 2 and t[field] is not None])]
            result[field] = dict(groups=len(values),
                median_mm=round(float(d.np.median(values)), 3) if len(values) >= 3 else None)
        summary[key] = result
    print("response to a common +/-0.2 px offset", summary)
    return summary


def axis_evidence(baseline, rows):
    """Post-seal only. One measurement per source, group and supported axis.

    The direct ruler error is diagnostic. It is not a released cuboid result.
    """
    report = {}
    for wall in (True, False):
        for axis, label in enumerate(("long", "short", "height")):
            pairs = []
            for item in baseline:
                row = rows[item["source"]]
                votes = [v for v in row["diagnostic"].get("evidence", []) if v["wall"] is wall]
                if axis == 2:
                    values = [v["measured_height_mm"] for v in votes]
                else:
                    values = [v["measured_span_mm"] for v in votes if
                              v["horizontal_long"] == (axis == 0) and v["measured_span_mm"] is not None]
                if values:
                    old = item["refine"]["signed_pct"][axis]
                    ratio = float(d.np.median(values))/row["refine"]["dims"][axis]
                    pairs.append((abs(old), abs((100.+old)*ratio-100.)))
            key = ("wall_" if wall else "contact_")+label
            report[key] = dict(n=len(pairs), reduced=sum(b < a for a, b in pairs),
                               initially_over_five=sum(a > 5. for a, b in pairs),
                               recovered_below_five=sum(a > 5. >= b for a, b in pairs),
                               introduced_over_five=sum(b > 5. >= a for a, b in pairs))
            if len(pairs) >= 3:
                report[key]["paired_median_abs_pct"] = d.np.round(d.np.median(pairs, axis=0), 3).tolist()
    print("unsupported axes excluded from diagnostics only", report)
    return report


def summarize(scores, rows):
    physical = [s for s in scores if s["role"] != "empty"]
    baseline = [s for s in physical if "rel_pct" in s["refine"]]
    result = {}
    for method in ARMS[1:]:
        changes = {}
        for key in ("pass_sides", "tight", "pass_all"):
            valid = [s for s in physical if key in s["refine"] and key in s[method]]
            changes[key] = dict(
                gains=sum(bool(s[method][key] and not s["refine"][key]) for s in valid),
                losses=sum(bool(s["refine"][key] and not s[method][key]) for s in valid))
        acted = [s for s in baseline if rows[s["source"]]["decisions"][method] == "used"]
        def peak(s, arm):
            return max(s[arm]["rel_pct"][:3])
        changes.update(used=len(acted), improved_max=sum(
            peak(s, method) < peak(s, "refine")-1e-6 for s in acted),
            worse_max=sum(peak(s, method) > peak(s, "refine")+1e-6 for s in acted))
        result[method] = changes
        print(method, changes)
    diagnostic = {}
    for group in ("any_upright", "panel", "contact", "both", "centre", "conflict", "no_ruler"):
        def selected(row):
            item = rows[row["source"]]["diagnostic"]
            return bool(dict(any_upright=item.get("upright_pairs"), panel=item.get("wall_votes"),
                         contact=item.get("contact_votes"), both=item.get("overlap"),
                         centre=item.get("centre_supported"),
                         conflict=any(item.get("conflict", {}).values()), no_ruler=not item.get("evidence"))[group])
        subjects = [r for r in baseline if selected(r)]
        diagnostic[group] = dict(count=len(subjects),
            misses=sum(not r["refine"]["pass_sides"] for r in subjects),
            above_five_pct=sum(max(r["refine"]["rel_pct"][:3]) > 5. for r in subjects))
    print("diagnostic subsets (overlap allowed)", diagnostic)
    return dict(changes=result, diagnostic=diagnostic, axes=axis_evidence(baseline, rows),
                sensitivity=residual_sensitivity(baseline, rows))


def grade_sealed(name, seal):
    d.require(sys.flags.no_user_site == 1 and sha(d.path(name)) == seal, "isolated_sealed_grade")
    pack = d.read(name)
    anchors, _, _ = info.previous(*PREVIOUS)
    d.require(pack["sources"] == version() and pack["scope"] == "e97_dev" and
              pack["prior"] == list(PREVIOUS) and pack["arms"] == list(ARMS) and pack["checked"] == 216
              and sum(pack["replay"].values()) == 27
              and not any(pack[key] for key in ("blind", "board", "publishable", "operator_confirmed"))
              and {k: v["refine"] for k, v in pack["rows"].items()} == anchors, "invalid_inputs")
    # Import the actual scoring module only after the independent digest and
    # source pins have been checked. No grade output can enter the estimator.
    import grade
    d.require(Path(grade.__file__).resolve() == d.DRIVER/"grade.py", "unexpected_grader")
    data = grade.evaluate(pack["rows"], ARMS)
    table = grade.report(data, ARMS, details=False)
    summary = summarize(data, pack["rows"])
    d.require(sha(d.path(name)) == seal and pack["sources"] == version(), "changed_during_grade")
    # Persist aggregates only. No graded per-exposure records or labels.
    d.save("v20_rim_summary", dict(scope="e97_dev", seal=seal, table=table,
           summary=summary, grade_sha256=sha(Path(grade.__file__)), publishable=False))


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("name")
    p.add_argument("seal")
    grade_sealed(**vars(p.parse_args()))
