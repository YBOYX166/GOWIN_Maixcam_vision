"""One isolated grading run for both pre-score experiments."""
from argparse import ArgumentParser
from collections import Counter
from itertools import combinations
from pathlib import Path
import json

import metric_grade
from pool_fit import directory, sealed, prior, hashes, d, info, mv, PREVIOUS, write

np = d.np
require = d.require
CONTROL = ("refine", "closed")
STRICT = tuple("strict_"+s for s in mv.ARMS)
MODES = CONTROL + STRICT + mv.ARMS


def verify(run, digest):
    data = sealed(directory(run)/"predictions.json", digest)
    require(data["scope"] == "e97_dev" and data["checked"] == 216 and data["sources"] == hashes()
            and data["arms"] == list(mv.ARMS) and data["prior"] == list(PREVIOUS)
            and not any(data[k] for k in ("publishable", "physical_identity", "blind",
                                           "board", "operator_confirmed")), "invalid_run")
    args = (data["original_run"], data["original_seal"])
    original = metric_grade.verify(*args)
    controls, graph, cam = prior(*args)
    rows = data["rows"]
    require({k: v["refine"] for k, v in rows.items()} == controls, "wrong_roster")
    for uid, row in rows.items():
        row["closed"] = original[uid]["closed"]
        row["decision"]["closed"] = original[uid]["decision"]["closed"]
        for arm in mv.ARMS:
            row["strict_"+arm] = original[uid][arm]
            row["decision"]["strict_"+arm] = original[uid]["decision"][arm]
            require(info.tr.shape(row[arm], cam) == row[arm], "invalid_geometry")
            if row["decision"][arm] != "used":
                require(row[arm] == controls[uid], "silent_alternate")
                continue
            refs = row["reports"][arm]["sources"]
            require("dims" in controls[uid] and "dims" in row[arm] and uid not in refs and
                    len(set(refs)) == len(refs) >= 2 and set(refs) <= graph[uid] and
                    all(b in graph[a] for a, b in combinations(refs, 2)), "invalid_support")
    return rows, args[1]


def main(run, digest):
    rows, original = verify(run, digest)
    import grade
    require(Path(grade.__file__).resolve() == d.DRIVER/"grade.py", "wrong_grader")
    data = grade.evaluate(rows, MODES)
    from field_lab_score import LIMITS
    boxes = [r for r in data if r["role"] != "empty"]
    measured = [r for r in boxes if r["role"] == "measured"]

    def passed(arm):
        sides = np.array([bool(r[arm]["pass_sides"]) for r in boxes])
        four = [ok and abs(1.-np.prod(np.array(r[arm]["estimate"][:3]) /
                                       r[arm]["truth"][:3]))*100. < LIMITS[r["tier"]]
                for ok, r in zip(sides, boxes, strict=True)]
        return dict(sides=sides, four=np.array(four), five=np.array(
            [bool(r[arm]["pass_all"]) for r in measured]),
            tight=np.array([bool(r[arm]["tight"]) for r in boxes]))

    def delta(before, after):
        return [int(np.sum(after & ~before)), int(np.sum(before & ~after))]

    tests = {arm: passed(arm) for arm in MODES}
    summary = {}
    for arm in MODES:
        available = [r[arm] for r in boxes if "estimate" in r[arm]]
        errors = np.array([v["rel_pct"][:4] for v in available])
        mm = np.array([abs(np.array(v["estimate"][:3])-v["truth"][:3]) for v in available])
        ranges = [r[arm]["rel_pct"][-1] for r in measured if "estimate" in r[arm]]
        rec = dict(passed={k: int(v.sum()) for k, v in tests[arm].items()},
                   empty_false=sum(bool(r[arm]["false"]) for r in data if r["role"] == "empty"),
                   n=len(available), range_n=len(ranges),
                   measured_sides=sum(bool(r[arm]["pass_sides"]) for r in measured),
                   pct_lwhv=np.percentile(errors, [50, 90], axis=0),
                   pct_worst=np.percentile(errors[:, :3].max(1), [50, 90]),
                   pct_range=np.percentile(ranges, [50, 90]),
                   mm_lwh=np.percentile(mm, [50, 90], axis=0))
        if arm != "refine":
            rec["decisions"] = dict(Counter(r["decision"][arm] for r in rows.values()))
            for k in CONTROL:
                rec["vs_"+k] = {f: delta(tests[k][f], a) for f, a in tests[arm].items()}
        summary[arm] = rec
        print(arm, json.dumps(rec, default=d.plain, allow_nan=False))
    write(directory(run)/"summary.json", dict(predictions=[original, digest],
          count=dict(boxes=len(boxes), measured=len(measured), empty=len(data)-len(boxes)),
          aggregate=summary, independent_objects=False, development_only=True,
          blind=False, board=False, publishable=False))


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("digest")
    main(**vars(parser.parse_args()))
