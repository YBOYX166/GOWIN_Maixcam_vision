"""Grade only a complete, manually SHA-pinned E97 development prediction."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

import memory_guard as guard

if __name__ == "__main__":
    guard.restrict()

from predict_vga import ARMS, d, output, require, source, ungraded, write


def comparison(records, rows):
    cases = [s for s in records if s["role"] != "empty"]
    summary = {}
    for name in ARMS:
        matched = [s for s in cases if all("rel_pct" in s[k] for k in ("refine", name))]
        before = [max(s["refine"]["rel_pct"][:3]) for s in matched]
        after = [max(s[name]["rel_pct"][:3]) for s in matched]
        change = {}
        for key in ("pass_sides", "tight", "pass_all"):
            selected = [s for s in cases if key in s[name] and key in s["refine"]]
            change[key] = dict(
                gains=sum(bool(s[name][key] and not s["refine"][key]) for s in selected),
                losses=sum(bool(s["refine"][key] and not s[name][key]) for s in selected))
        reasons = Counter(rows[s["source"]][name].get("reason", "accepted") for s in cases)
        item = dict(accepted=sum("rel_pct" in s[name] for s in cases),
                    passes=sum(bool(s[name]["pass_sides"]) for s in cases),
                    tight=sum(bool(s[name]["tight"]) for s in cases),
                    gains_losses=change, mutual=len(matched), outcomes=dict(reasons))
        if matched:
            shift = d.np.array(after)-before
            item.update(better=int((shift < -1.e-7).sum()), worse=int((shift > 1.e-7).sum()),
                        median_peak_pct=d.np.round(d.np.median([before, after], axis=1), 4).tolist())
        summary[name] = item
        print(name, item)
    return summary


def grade_sealed(run, expected):
    require(sys.flags.no_user_site == 1 and sys.dont_write_bytecode and ungraded()
            and d.np.__version__ == "1.26.4", "isolated_process")
    path = output(run)
    f = path/"prediction.json"
    check = f.with_suffix(".sha256")
    require(f.resolve() == f and check.resolve() == check and not (path/"summary.json").exists(),
            "unavailable_prediction")
    payload = f.read_bytes()
    require(sha256(payload).hexdigest() == expected == check.read_text(encoding="ascii").strip(),
            "external_hash_required")
    result = json.loads(payload)
    require(result["source"] == source() and result["kind"] == "E97-vga-rim-1" and
            result["prediction_numpy"] == "2.0.2" and result["methods"] == list(ARMS) and
            result["development_only"] is True and result["held_out"] is False and
            result["accuracy_verified"] is False and len(result["rows"]) == 27 and
            all(all(a in row for a in ARMS) for row in result["rows"].values()), "unknown_claim")
    guard.free()
    import grade
    require(Path(grade.__file__).resolve() == d.DRIVER/"grade.py", "wrong_grader")
    records = grade.evaluate(result["rows"], ARMS)
    report = grade.report(records, ARMS, details=False)
    change = comparison(records, result["rows"])
    require(result["source"] == source() and f.read_bytes() == payload, "modified_after_seal")
    summary = dict(development_only=True, accuracy_verified=False, grade_numpy=d.np.__version__,
                   input_sha256=expected, source=result["source"], report=report, change=change,
                   peak=guard.peak())
    print("peak", summary["peak"], "summary", write(path/"summary.json", summary))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("expected")
    grade_sealed(**vars(parser.parse_args()))
