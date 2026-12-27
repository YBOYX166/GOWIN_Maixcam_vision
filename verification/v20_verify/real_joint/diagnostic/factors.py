"""Post-seal aggregate decomposition. No per-observation identifiers or labels leave here."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from field_check import d, np, req, room, directory, verify, sha, write, ARMS


def contrast(records, limits):
    measured = [s for s in records if s["role"] == "measured"]
    req(len(measured) == 10, "unexpected_measured_set")
    visual, delta, outcomes = {}, {}, {}
    for arm in ARMS:
        failed = Counter()
        side_counts = Counter()
        mask = []
        ready = []
        signed = []
        calls = []
        for row in measured:
            total = row[arm]
            ok = "estimate" in total
            calls.append(ok)
            if not ok:
                failed["no_model"] += 1
                mask.append([False] * 5)
                ready.append([False] * 3)
                continue
            cap = limits[row["tier"]]
            passed = np.asarray(total["rel_pct"]) < cap
            req(passed.shape == (5,) and passed.all() == total["pass_all"]
                and passed[:3].all() == total["pass_sides"], "metric_mismatch")
            mask.append(passed)
            signed.append(total["signed_pct"][-1])
            side_counts[int((~passed[:3]).sum())] += 1
            reason = "".join(label for label, good in
                             zip("SVD", (passed[:3].all(), *passed[3:]), strict=True) if not good)
            failed[reason or "all_ok"] += 1
            # Isolating a measured dimension also changes its derived volume.
            # This is an oracle diagnostic, never an actual performance result.
            fractions = np.array(total["estimate"][:3]) / total["truth"][:3]
            enabled = []
            for k in range(3):
                hold = np.delete(passed[:3], k)
                v = abs(1.-np.delete(fractions, k).prod()) * 100.
                enabled.append(bool(not passed.all() and hold.all() and v < cap and passed[4]))
            ready.append(enabled)
        ok = np.asarray(mask)
        sides = ok[:, :3].all(1)
        all_ok = np.column_stack((ok, sides, sides & ok[:, 3], sides & ok[:, 4], ok.all(1)))
        outcomes[arm] = all_ok
        visual[arm] = dict(total=len(calls), models=sum(calls), breakdown=dict(failed),
                           count_failing_sides=dict(side_counts), passes=all_ok.sum(0),
                           nonpass_single_side_repair=np.sum(ready, axis=0),
                           signed_range_positive=sum(float(v) > 0. for v in signed),
                           signed_range_pct_median=float(np.median(signed)) if signed else None)
    for reference in ("refine", "closed"):
        delta[reference] = {}
        for name, flags in outcomes.items():
            prior = outcomes[reference]
            delta[reference][name] = dict(gain=(flags & ~prior).sum(0), loss=(prior & ~flags).sum(0))
    return dict(fields="L W H V D S SV SD SVD", scores=visual, transitions=delta)


def run(name, prediction, summary):
    rows = verify(name, prediction)
    destination = directory(name)
    scores = destination / "summary.json"
    stamp = scores.with_suffix(".sha256")
    req(scores.resolve() == scores and stamp.resolve() == stamp and
        sha(scores) == summary == stamp.read_text("ascii").strip(), "summary_checksum")
    sealed = json.loads(scores.read_bytes())
    req(sealed["prediction_sha256"] == prediction and sealed["development_only"]
        and not sealed["blind"] and not sealed["publishable"], "summary_scope")
    import grade
    req(Path(grade.__file__).resolve() == d.DRIVER / "grade.py", "wrong_grader")
    records = grade.evaluate(rows, ARMS)
    from field_lab_score import LIMITS
    result = contrast(records, LIMITS)
    for k, v in result["scores"].items():
        prev = sealed["aggregate"][k]
        req(v["models"] == prev["range_n"] and v["passes"][5] == prev["measured_sides"]
            and v["passes"][8] == prev["success"]["five"], "incompatible_summary")
        print(k, json.dumps(v, default=d.plain))
    print("closed relative to refine", json.dumps(result["transitions"]["refine"]["closed"],
                                                   default=d.plain))
    write(destination / "breakdown.json", dict(result, prediction=prediction, summary=summary,
          source=sha(Path(__file__)), peak_mib=room(), blind=False, publishable=False))


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("prediction")
    parser.add_argument("summary")
    run(**vars(parser.parse_args()))
