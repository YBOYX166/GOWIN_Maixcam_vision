"""Full E97 development A/B. 'axis' is only the parent's internal slot.
No capture or score metadata enters the numerical correction. Predict and
score must run in separate interpreters, with an externally pinned seal.
"""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"axis_refit"))
import predict_axis as p
from predict_axis import require, room, np
import dev_refit

NAMES = {"axis":"wide", "axis_slope":"wide_slope", "axis_absolute":"wide_absolute"}
METHODS = (*p.CONTROL, *NAMES.values())
SCOPE = dict(**p.SCOPE, schema="e97_wide_v1", pairs=216, observations_only=True)


def setup(tag):
    require(re.fullmatch(r"[0-9]{2}", tag), "invalid_run")
    folder = p.d.ROOT/".sim_out"/"v20"/"dev_votes"/tag
    require(folder.resolve() == folder, "output_path")
    paths = {n:p.sha(HERE/n) for n in ("opposite.py","dev_refit.py","dev_compare.py")}
    pins = dict(branch=paths, controls=p.versions())
    return folder, pins, sha256(p.canonical([pins, METHODS, p.PARENT, SCOPE])).hexdigest()


def stamp(ev):
    q, mask = ev.observed
    return sha256(q.tobytes()).digest(), sha256(mask.tobytes()).digest()


def observe(frames, original, cam, cycles):
    base = original["refine"]
    record = dict(axis=base, why="no_original_model", counts={}, precision={})
    if "dims" not in base:
        return record
    require(len(frames) == 8, "not_stationary_burst")
    initial, current, repeated = p.tr.anchors(frames, dict(cam))
    require(current is not None and repeated == base and stamp(initial.evidence) == stamp(current.evidence),
            "wrong_anchor")
    original_hash = stamp(current.evidence)
    try:
        candidate = dev_refit.propose(initial,cam,record["counts"])
        model = p.tr.shape(candidate, cam)
        record["axis"] = p.check_candidate(frames, current, base, model)
        record["why"] = "used"
    except p.measure.NUMERIC as ex:
        record["why"] = str(ex)[:80] or "numerical_refusal"
    require(stamp(current.evidence) == original_hash and "original" in record["counts"],
            "changed_or_missing_evidence")
    if cycles:
        # The printed-panel graph and weighting rays always use originals.
        try:
            info = p.fi.observations(record["axis"], cam, *current.evidence.observed)
            record["precision"] = {k:info[k].p.tolist() for k in p.TRANSFER.values()}
        except p.measure.NUMERIC as ex:
            record["transfer_refused"] = str(ex)[:75] or "no_precision"
    return record


def proposal(key, frames, old, cam, graph, first, models, precision):
    row = p.transfer(key,frames,old,cam,graph,first,models,precision)
    result = {name:row[name] for name in p.CONTROL}
    result.update({name:row[k] for k,name in NAMES.items()})
    result["choice"] = {name:row["choice"][k] for k,name in NAMES.items()}
    return result


def predict(tag):
    require(p.isolated() and np.__version__ == "2.0.2" and p.native.connect(), "fit_env")
    room()
    folder, pins, salt = setup(tag)
    folder.mkdir(parents=True, exist_ok=True)
    out = folder/"predictions.json"
    require(not out.exists() and not out.with_suffix(".sha256").exists(), "already_sealed")
    controls, graph, cam = p.controls()
    first, rows = {}, {}
    for key, frames, camera in p.samples():
        room()
        require(key in controls and key not in first and camera == cam and p.isolated(), "roster")
        item = p.partition(folder, key, salt, "obs")
        if item is None:
            item = observe(frames,controls[key],cam,p.fi.triangles(key,graph))
            item = p.partition(folder, key, salt, "obs", item)
        first[key] = item
        del frames
    require(first.keys() == controls.keys(), "missing_group")
    models, precision = p.geometry(first)
    for key, frames, camera in p.samples():
        room()
        require(key in first and key not in rows and camera == cam and p.isolated(), "roster")
        result = p.partition(folder, key, salt, "pose")
        if result is None:
            result = proposal(key,frames,controls[key],cam,graph,first[key],models,precision)
            result = p.partition(folder, key, salt, "pose",result)
        rows[key] = result
        del frames
    require(first.keys() == rows.keys() and setup(tag)[1] == pins and p.isolated(), "incomplete")
    p.write(out,dict(**SCOPE, tag=tag, parent=p.PARENT, methods=METHODS, source=pins, salt=salt,
                     observations=first, rows=rows, peak_mib=room()))
    print("SEALED",tag,p.sha(out))


def verify(tag, seal):
    require(sys.flags.no_user_site and np.__version__ == "1.26.4" and p.isolated(), "score_env")
    room()
    folder, pins, salt = setup(tag)
    src = folder/"predictions.json"
    sig = src.with_suffix(".sha256")
    require(src.resolve() == src and sig.resolve() == sig and p.sha(src) == seal ==
            sig.read_text(encoding="ascii").strip(), "unsealed")
    saved = json.loads(src.read_bytes())
    first, rows = saved["observations"], saved["rows"]
    require(saved == dict(**SCOPE, tag=tag, parent=list(p.PARENT), methods=list(METHODS),
                          source=pins, salt=salt, observations=first, rows=rows,
                          peak_mib=saved["peak_mib"]), "different_experiment")
    original, graph, cam = p.controls()
    require(first.keys() == rows.keys() == original.keys(), "roster_changed")
    p.geometry(first)
    total = Counter()
    for key, row in rows.items():
        item = first[key]
        require(item == p.partition(folder,key,salt,"obs") and
                row == p.partition(folder,key,salt,"pose"), "checkpoint_changed")
        require(all(row[k] == original[key][k] for k in p.CONTROL) and
                item["axis"] == row["wide"] and item["why"] == row["choice"]["wide"],
                "changed_control")
        if "dims" in row["refine"]:
            c = item["counts"]
            require(0 <= c["changed"] <= c["suggested"] <= c["queried"] <= c["original"] <= 480*640
                    and c["suggested"] == c["blocked"]+c["changed"]
                    and c["batches"] == (c["queried"]+1023)//1024, "wrong_support")
            total.update(c)
        else:
            require(not item["counts"] and not item["precision"] and item["why"] == "no_original_model",
                    "invented_object")
        for method, name in NAMES.items():
            require(p.tr.shape(row[name],cam) == row[name], "invalid_geometry")
            if row["choice"][name] != "used":
                require(row[name] == row["refine" if method == "axis" else "wide"], "wrong_fallback")
                continue
            require("dims" in row["refine"] and "dims" in row[name], "missing_candidate")
            if method == "axis":
                require(item["counts"]["changed"] > 0, "duplicate_arm")
            else:
                cycles = p.fi.triangles(key, graph)
                members = {key} | {m for pair in cycles for m in pair}
                require(cycles and all(p.TRANSFER[method] in first[m]["precision"] for m in members),
                        "unwitnessed")
    require(p.sha(src) == seal and p.isolated() and pins == setup(tag)[1], "changed_report")
    return rows, total, folder


def score(tag, seal):
    rows, counts, folder = verify(tag,seal)
    import grade
    require(Path(grade.__file__).resolve() == p.d.DRIVER/"grade.py", "scorer")
    results = grade.evaluate(rows, METHODS)
    from field_lab_score import LIMITS
    poses = [r for r in results if r["role"] != "empty"]
    measured = [r for r in poses if r["role"] == "measured"]
    require((len(results), len(poses), len(measured)) == (27, 21, 10), "fixed_counts")

    def flags(m):
        sides = np.array([r[m]["pass_sides"] for r in poses], bool)
        joint = np.array([ok and r[m]["rel_pct"][3] < LIMITS[r["tier"]]
                          for r,ok in zip(poses, sides, strict=True)], bool)
        return dict(sides=sides, four=joint, tight=np.array([r[m]["tight"] for r in poses], bool),
                    five=np.array([r[m]["pass_all"] for r in measured], bool))

    scores = {}
    controls = {"wide":"refine","wide_slope":"slope","wide_absolute":"absolute"}
    for name in METHODS:
        hits = flags(name)
        raw = np.array([r[name]["rel_pct"][:4] for r in poses if "estimate" in r[name]])
        sides = raw[:, :3].max(axis=1)
        s = dict(counts={key:int(x.sum()) for key,x in hits.items()}, returned=len(raw),
                 false_empty=sum(bool(r[name]["false"]) for r in results if r["role"] == "empty"),
                 sides_median=np.median(raw[:, :3], axis=0).round(5).tolist(),
                 max_side_p50_p90=np.percentile(sides, [50, 90]).round(5).tolist(),
                 volume_p50_p90=np.percentile(raw[:, 3], [50, 90]).round(5).tolist())
        if name in controls:
            s["proposals"] = dict(Counter(r["choice"][name] for r in rows.values()))
            for ref in ("refine", "absolute", "slope"):
                before = flags(ref)
                s["vs_"+ref] = {key:[int((~before[key] & x).sum()), int((before[key] & ~x).sum())]
                                for key, x in hits.items()}
        scores[name] = s
        print(name, s["counts"], s["max_side_p50_p90"], s.get("vs_refine", {}))
    for name, expected in zip(p.CONTROL, [(9, 4, 2), (10, 6, 2), (11, 4, 2)], strict=True):
        require(tuple(scores[name]["counts"][k] for k in ("sides", "four", "five")) == expected,
                "baseline_changed")
    p.write(folder/"summary.json", dict(**SCOPE, input=seal, observed=counts,
                                        methods=scores, peak_mib=room()))


if __name__ == "__main__":
    {"predict":predict, "score":score}[sys.argv[1]](*sys.argv[2:])
