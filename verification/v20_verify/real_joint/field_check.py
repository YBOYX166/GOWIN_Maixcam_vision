"""Seal verification precedes the standard E97 scoring import."""
from argparse import ArgumentParser
from collections import Counter
from itertools import combinations
import json
from pathlib import Path
import sys

from field_fit import ARMS, PREVIOUS, d, info, directory, sources, write, sha, base, ungraded, room

req = d.require
np = d.np


def verify(run, digest):
    room()
    pred = directory(run) / "predictions.json"
    receipt = pred.with_suffix(".sha256")
    req(sys.flags.no_user_site and np.__version__ == "1.26.4" and ungraded(), "isolate_scoring")
    req(pred.resolve() == pred and receipt.resolve() == receipt and
        sha(pred) == digest == receipt.read_text("ascii").strip(), "invalid_seal")
    packet = json.loads(pred.read_bytes())
    req(packet["scope"] == "e97_dev" and packet["arms"] == list(ARMS)
        and packet["prior"] == list(PREVIOUS) and packet["checked"] == 216
        and packet["sources"] == sources() and
        not any(packet[k] for k in ("operator_confirmed", "blind", "board", "publishable",
                                     "physical_identity")), "invalid_sources")
    baseline, graph, cam = info.previous(*PREVIOUS)
    rows = packet["rows"]
    req({k: r["refine"] for k, r in rows.items()} == baseline, "different_roster")
    for uid, row in rows.items():
        for arm in ARMS[1:]:
            refs = row["reports"][arm]["sources"]
            req(info.tr.shape(row[arm], cam) == row[arm], "changed_geometry")
            if row["decision"][arm] != "used":
                req(row[arm] == baseline[uid], "unknown_fallback")
                continue
            req("dims" in baseline[uid] and "dims" in row[arm] and uid not in refs and
                len(set(refs)) == len(refs) >= 2 and set(refs) <= graph[uid], "invalid_support")
            if arm != "closed":
                ratios = row["reports"][arm]["residual"]["photometric_ratios"]
                req(ratios[0] <= 1.05 and ratios[1] <= 1.10, "unverified_print")
                req(all(b in graph[a] for a, b in combinations(refs, 2)), "not_all_direct")
            else:
                req(set(refs) == {k for pair in base.triad.triangles(uid, graph) for k in pair},
                    "changed_control")
    return rows


def main(run, digest):
    rows = verify(run, digest)
    import grade
    req(Path(grade.__file__).resolve() == d.DRIVER/"grade.py", "wrong_grader")
    scored = grade.evaluate(rows, ARMS)
    from field_lab_score import LIMITS
    boxes = [r for r in scored if r["role"] != "empty"]
    measured = [r for r in boxes if r["role"] == "measured"]

    req((len(scored), len(boxes), len(measured)) == (27, 21, 10), "unexpected_roll")

    def flags(arm):
        sides = [bool(r[arm]["pass_sides"]) for r in boxes]
        four = [ok and abs(1.-np.prod(np.array(r[arm]["estimate"][:3]) /
                                       r[arm]["truth"][:3]))*100. < LIMITS[r["tier"]]
                for ok, r in zip(sides, boxes, strict=True)]
        return dict(sides=sides, four=four, five=[bool(r[arm]["pass_all"]) for r in measured],
                    tight=[bool(r[arm]["tight"]) for r in boxes])

    def changes(old, new):
        a, b = np.array(old), np.array(new)
        return [int(np.sum(b & ~a)), int(np.sum(a & ~b))]

    output = {}
    for arm in ARMS:
        trials = flags(arm)
        count = {k: int(sum(v)) for k, v in trials.items()}
        available = [r[arm] for r in boxes if "estimate" in r[arm]]
        mm = np.array([np.abs(np.array(v["estimate"][:3])-v["truth"][:3]) for v in available])
        errors = np.array([v["rel_pct"][:4] for v in available])
        ranges = np.array([r[arm]["rel_pct"][-1] for r in measured if "estimate" in r[arm]])
        false = sum(bool(r[arm]["false"]) for r in scored if r["role"] == "empty")
        report = dict(success=count, models=len(available), empty_false=false,
                      range_n=len(ranges), measured_sides=sum(bool(r[arm]["pass_sides"])
                                                              for r in measured),
                      mm_lwh=np.percentile(mm, [50, 90], axis=0),
                      pct_lwhv=np.percentile(errors, [50, 90], axis=0),
                      pct_worst=np.percentile(errors[:, :3].max(1), [50, 90]),
                      pct_range=np.percentile(ranges, [50, 90]))
        if arm != "refine":
            report["decisions"] = dict(Counter(r["decision"][arm] for r in rows.values()))
        for ref in ("refine", "closed"):
            report["vs_"+ref] = {k: changes(flags(ref)[k], v) for k, v in trials.items()}
        output[arm] = report
        print(arm, json.dumps(report, default=d.plain, allow_nan=False))
    peak = room()
    print("peak resident MiB", peak)
    write(directory(run)/"summary.json", dict(prediction_sha256=digest, aggregate=output, peak_mib=peak,
          denominators=dict(boxes=len(boxes), measured=len(measured), empty=len(scored)-len(boxes)),
          independent_objects=False, development_only=True, blind=False, publishable=False))


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("digest")
    main(**vars(parser.parse_args()))
