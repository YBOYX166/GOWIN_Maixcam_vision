"""Perform the single aggregate grade of both nomination routes after sealing."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

import memory_guard as guard

if __name__ == "__main__":
    guard.restrict()

import predict_pillar as exp
from predict_pillar import ARMS, d, first, require, source


def changes(records, rows):
    cases = [s for s in records if s["role"] != "empty"]
    result = {}
    for name in ARMS:
        item = dict(outputs=sum("rel_pct" in s[name] for s in cases),
                    passes=sum(bool(s[name]["pass_sides"]) for s in cases),
                    tight=sum(bool(s[name]["tight"]) for s in cases))
        for key in ("pass_sides", "tight", "pass_all"):
            valid = [s for s in cases if key in s[name] and key in s["refine"]]
            item[key+"_gain_loss"] = [
                sum(bool(s[name][key] and not s["refine"][key]) for s in valid),
                sum(bool(s["refine"][key] and not s[name][key]) for s in valid)]
        mutual = [s for s in cases if "rel_pct" in s[name] and "rel_pct" in s["refine"]]
        item["mutual"] = len(mutual)
        if mutual:
            err = d.np.asarray([[s[k]["rel_pct"][:3] for s in mutual] for k in ("refine", name)])
            peak = err.max(2)
            diff = peak[1]-peak[0]
            item.update(median_max_pct=d.np.round(d.np.median(peak, axis=1), 4).tolist(),
                        median_sides_pct=d.np.round(d.np.median(err, axis=1), 4).tolist(),
                        better_worse=[int((diff < -1.e-7).sum()), int((diff > 1.e-7).sum())])
        item["outcomes"] = dict(Counter(rows[s["source"]][name].get("reason", "accepted")
                                        for s in cases))
        result[name] = item
        print(name, item)
    return result


def grade_sealed(run, expected):
    require(sys.flags.no_user_site == 1 and sys.dont_write_bytecode and first.ungraded() and
            d.np.__version__ == "1.26.4", "isolated_process")
    folder = first.output(run)
    f = folder/"prediction.json"
    check = f.with_suffix(".sha256")
    require(f.resolve() == f and check.resolve() == check and not (folder/"summary.json").exists(),
            "unavailable_prediction")
    payload = f.read_bytes()
    require(sha256(payload).hexdigest() == expected == check.read_text(encoding="ascii").strip(),
            "external_hash_required")
    pack = json.loads(payload)
    require(pack["source"] == source() and pack["kind"] == "E97-vga-rim-2" and
            pack["prediction_numpy"] == "2.0.2" and pack["methods"] == list(ARMS) and
            pack["development_only"] is True and pack["held_out"] is False and
            pack["accuracy_verified"] is False and len(pack["rows"]) == 27 and
            all(all(k in row for k in ARMS) for row in pack["rows"].values()), "unknown_claim")
    if pack["original"] is not None:
        original = exp.initial()
        require(pack["original"] == exp.INITIAL and
                all(row[k] == original["rows"][key][k] for key, row in pack["rows"].items()
                    for k in ARMS[:3]), "modified_initial_predictions")
    guard.free()
    import grade
    require(Path(grade.__file__).resolve() == d.DRIVER/"grade.py", "wrong_grader")
    records = grade.evaluate(pack["rows"], ARMS)
    report = grade.report(records, ARMS, details=False)
    change = changes(records, pack["rows"])
    require(pack["source"] == source() and f.read_bytes() == payload, "modified_after_seal")
    summary = dict(development_only=True, accuracy_verified=False, grade_numpy=d.np.__version__,
                   input_sha256=expected, source=pack["source"], report=report, change=change,
                   peak=guard.peak())
    print("peak", summary["peak"], "summary", first.write(folder/"summary.json", summary))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("expected")
    grade_sealed(**vars(parser.parse_args()))
