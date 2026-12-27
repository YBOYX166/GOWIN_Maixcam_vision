"""Only the three sealed synthetic development suites. LIVE is a read-only veto.

Disable grading until all individual heights and triple tests are sealed.
A group without a roof is still in the denominator. No branch may authorise a
measurement or replace a prior decision in this diagnostic.
"""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "continuity"))
import native_limits as n
from native_limits import require, digest, np, ROOT, SUITES
from geometry_v11 import measure
from geometry_v11.v20 import levels
from anchor_trials import checkpoint, canonical, ORDER


def source():
    code = n.bindings()
    for path in (Path(__file__), Path(checkpoint.__code__.co_filename)):
        code[path.relative_to(ROOT).as_posix()] = digest(path)
    return code


def save(path, obj):
    with path.open("xb") as f:
        f.write(canonical(obj))
    print(path.name, digest(path))


def check(seeds, views, records, live, cam):
    """Compute all proposals before opening any of the three tail sets."""
    trials = []
    try:
        h = levels.shared(views)
        candidates = [levels.replace_height(v, cam, h) for v in seeds]
        together = dict(height=h, reason="ok")
    except measure.NUMERIC as exc:
        candidates = [None] * 3
        together = dict(height=None, reason=str(exc)[:72])
    for base, row, common in zip(seeds, records, candidates, strict=True):
        own = levels.replace_height(base, cam, row["height"]) if row["height"] is not None else None
        trials.append((base, own, common))
    for proposals, row, tail in zip(trials, records, live, strict=True):
        fs = n.work._fields(tail, 3)
        row["strict"] = [bool(n.work._one(m, cam, fs)["strict"]) for m in proposals]
    return dict(views=records, group=together, accepted=False, metric_authorized=False)


def predict(key):
    n.room()
    n.isolated()
    root = n.mobile.dest(key)
    require(not (root / "levels.json").exists(), "choose_new_prediction")
    code = source()
    reference = n.priors(code)
    root.mkdir(exist_ok=True)
    require(
        all(
            k.is_file() and k.name in {f"step_{i:02d}.json" for i in range(len(ORDER))}
            for k in root.iterdir()
        ),
        "unrelated_files",
    )
    signature = sha256(canonical(code)).hexdigest()
    output = []
    for suite in SUITES:
        tokens = []
        for seq, frames, c, token in n.inputs(suite):
            n.room()
            group, i = divmod(seq, 4)
            ids, cam, bases = reference[suite, group]
            require(
                cam == c and seq == len(tokens) and token == ids[seq] and token not in tokens,
                "wrong_inputs",
            )
            tokens.append(token)
            if i == 0:
                views, records, live = [], [], []
                mark = dict(
                    step=ORDER.index((suite, group)),
                    name=suite,
                    group=group,
                    code=signature,
                    source=SUITES[suite],
                    prior=n.PRIOR,
                )
                saved = checkpoint(root, mark)
            if saved is None:
                v, rec = levels.inspect(frames[:8], cam, bases[i] if i < 3 else None)
                if i < 3:
                    views.append(v)
                    records.append(rec)
                    live.append([(f["disp_q"].copy(), f["conf"] & n.wire.CONF_LIVE) for f in frames[8:]])
                else:
                    require(rec["reason"] == "no_box" and v is None, "no_seed_control")
                    saved = checkpoint(root, mark, check(bases, views, records, live, cam))
                del v, rec
            if i == 3:
                views.clear()
                live.clear()
                output.append(saved)
                print("group", len(output), saved["group"]["reason"], "peak", n.peak(), flush=True)
            del frames
        require(tokens == ids, "missing_exposures")
    n.room()
    n.isolated()
    require(len(output) == 7 and source() == code, "drift")
    print("individual", Counter(s["reason"] for block in output for s in block["views"]))
    save(
        root / "levels.json",
        dict(
            prior=n.PRIOR,
            code=code,
            rows=output,
            synthetic=True,
            blind=False,
            eligible=False,
            peak=n.peak(),
            suites=SUITES,
        ),
    )


def grade(key, seal):
    n.room()
    n.isolated()
    path = n.mobile.dest(key) / "levels.json"
    require(
        path.resolve() == path and path.stat().st_size < 1000000 and digest(path) == seal, "wrong_seal"
    )
    record = json.loads(path.read_bytes())
    require(
        record["synthetic"]
        and not record["blind"]
        and not record["eligible"]
        and record["code"] == source()
        and record["suites"] == SUITES
        and record["prior"] == n.PRIOR,
        "source_drift",
    )
    prior = n.priors(record["code"])
    for block in record["rows"]:
        require(
            len(block["views"]) == 3
            and all(len(r["strict"]) == 3 for r in block["views"])
            and not block["accepted"]
            and not block["metric_authorized"],
            "unsafe_output",
        )
        for field in (block["group"], *block["views"]):
            require((field["height"] is not None) == (field["reason"] == "ok"), "state")
    require(len(record["rows"]) == len(prior) == len(ORDER) == 7 and digest(path) == seal, "incomplete")
    n.isolated()
    import assess
    import material_grade
    import shift_grade

    plans = {s: assess.schedule(s) for s in SUITES}
    diff, strict = Counter(), Counter()
    errors = {
        k: [] for k in ("initial", "single", "matched_start", "matched_single", "shared", "shared_start")
    }
    for (name, g), block in zip(ORDER, record["rows"], strict=True):
        _, cam, seeds = prior[name, g]
        plan = plans[name]
        t = [item["object"] for item in plan["slots"][g * 4 : g * 4 + 4]]
        require(t[3] is None and all(t[:3]), "wrong_control")
        same = name == "shift_walk" or len({obj["identity"] for obj in t[:3]}) == 1
        limit = {2000: 2.0, 3000: 3.0}[plan["tier"]]
        diff["same" if same else "swap"] += 1
        group_h = block["group"]["height"]
        if group_h is not None:
            diff["height_consistent" if same else "swapped_height_also_consistent"] += 1
            diff["all_live" if same else "swapped_all_live"] += int(
                all(v["strict"][2] for v in block["views"])
            )

        def error(target, model):
            geo = shift_grade.geometry(model, cam)
            e = (
                shift_grade.compare(target, geo)["errors_pct"]
                if name == "shift_walk"
                else material_grade.compare(target, geo, limit)["errors"]
            )
            require(len(e) == 5 and min(e) >= 0.0 and np.isfinite(e).all(), "invalid_errors")
            return np.array(e)

        for row, seed, truth in zip(block["views"], seeds, t[:3], strict=True):
            base = error(truth, seed)
            own = row["height"]
            test = error(truth, levels.replace_height(seed, cam, own)) if own is not None else base
            errors["initial"].append(base)
            errors["single"].append(test)
            strict["base"] += int(row["strict"][0])
            if own is not None:
                errors["matched_start"].append(base)
                errors["matched_single"].append(test)
                strict["changed"] += int(row["strict"][1])
                strict["prior_on_changed"] += int(row["strict"][0])
            if same and group_h is not None:
                errors["shared_start"].append(base)
                errors["shared"].append(error(truth, levels.replace_height(seed, cam, group_h)))
            for arm, v in (("initial", base), ("single", test)):
                diff[arm + "_height"] += int(v[2] < limit)
                diff[arm + "_five"] += int(max(v) < limit)
    require(diff["same"] == 5 and diff["swap"] == 2 and len(errors["initial"]) == 21, "wrong_scope")
    report = dict(
        aggregate=dict(diff),
        native_checks=dict(strict),
        median_hvd_pct={
            k: (np.round(np.median(v, axis=0)[2:], 4).tolist() if v else None) for k, v in errors.items()
        },
        n={k: len(v) for k, v in errors.items()},
    )
    print(report)
    save(
        path.with_name("level_summary.json"),
        dict(report=report, seal=seal, synthetic=True, eligible=False),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("key")
    ap.add_argument("--grade")
    args = ap.parse_args()
    if args.grade:
        grade(args.key, args.grade)
    else:
        predict(args.key)
