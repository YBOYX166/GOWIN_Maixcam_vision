"""Validate all frozen decisions before loading the independent E97 grader."""
from collections import Counter
from pathlib import Path
import sys

from experiment import (ARMS, METHODS, SCOPE, controls, d, digest, folder, np, require, room,
                        save, sealed, source, ungraded, verify)


def summarize(records, prior):
    from field_lab_score import LIMITS
    targets = [r for r in records if r["role"] != "empty"]
    measured = [r for r in targets if r["role"] == "measured"]
    empty = [r for r in records if r["role"] == "empty"]
    recovered = [r for r in targets if prior[r["source"]]["attempted"]]
    require((len(records), len(targets), len(measured), len(empty), len(recovered))
            == (27, 21, 10, 6, 2), "wrong_denominator")

    def flags(name):
        sides = [bool(r[name]["pass_sides"]) for r in targets]
        four = [ok and r[name]["rel_pct"][3] < LIMITS[r["tier"]]
                for ok, r in zip(sides, targets, strict=True)]
        return dict(sides=sides, four=four, five=[bool(r[name]["pass_all"]) for r in measured],
                    tight=[bool(r[name]["tight"]) for r in targets])

    def changes(old, current):
        return [int((np.logical_not(old) & current).sum()), int((np.logical_not(current) & old).sum())]

    summary = {}
    for method in ARMS:
        hits = flags(method)
        errors = [r[method]["rel_pct"][:4] for r in recovered if "rel_pct" in r[method]]
        item = dict(counts={k: int(sum(v)) for k, v in hits.items()},
                    models=sum("rel_pct" in r[method] for r in targets),
                    false_empty=sum(bool(r[method]["false"]) for r in empty),
                    recovered=len(errors),
                    recovered_pass=sum(bool(r[method]["pass_sides"]) for r in recovered),
                    recovered_median_lwhv_pct=np.median(errors, axis=0).round(5).tolist()
                    if errors else [])
        for ref in ("refine", "registered_refine", "absolute", "front_bundle", "full"):
            before = flags(ref)
            item["gain_loss_vs_" + ref] = {k: changes(before[k], hits[k]) for k in hits}
        summary[method] = item
    for name, expected in (("refine", (19, 9, 4, 2)), ("registered_refine", (19, 9, 4, 2)),
                           ("absolute", (19, 11, 4, 2)),
                           ("front_bundle", (21, 9, 4, 2))):
        row = summary[name]
        require((row["models"], *(row["counts"][m] for m in ("sides", "four", "five")))
                == expected and row["false_empty"] == 0, "baseline_score_mismatch")
    return summary


def main(code, expected):
    require(sys.flags.no_user_site and np.__version__ == "1.26.4" and ungraded(), "scoring_environment")
    room()
    root = folder(code)
    path = root / "predictions.json"
    target = root / "summary.json"
    require(not target.exists() and not target.with_suffix(".sha256").exists(), "already_graded")
    raw = sealed(path, expected)
    camera, _, prior = controls()
    rows = verify(raw, camera, prior)
    require(ungraded() and digest(path) == expected, "changed_before_grading")
    import grade
    require(Path(grade.__file__).resolve() == d.DRIVER / "grade.py", "wrong_grader")
    summary = summarize(grade.evaluate(rows, ARMS), prior)
    reasons = {m: dict(Counter(r["trials"][m]["audit"]["reason"] for r in raw["queries"].values()))
               for m in METHODS}
    require(digest(path) == expected and raw["source"] == source(), "source_drift")
    for method, result in summary.items():
        print(method, "models", result["models"], result["counts"], "false", result["false_empty"],
              "recovered", result["recovered"], "pass", result["recovered_pass"])
    save(target, dict(scope=SCOPE, prediction=expected, summary=summary, refusal_counts=reasons,
                      targets=21, empty=6, measured=10, originally_unmodeled=2,
                      prediction_peak_mib=raw["peak_mib"], scoring_peak_mib=room()))


if __name__ == "__main__":
    main(*sys.argv[1:])
