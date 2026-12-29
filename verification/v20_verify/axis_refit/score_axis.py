"""Separate development grading. Only aggregate metrics leave this process."""
from collections import Counter
from pathlib import Path
import json
import sys

import predict_axis as p
from predict_axis import np, sha, require, room, d, write, TRANSFER, METHODS, CONTROL, SCOPE


def verify(tag, seal):
    require(sys.flags.no_user_site and np.__version__ == "1.26.4" and p.isolated(), "grading_env")
    room()
    folder = p.directory(tag)
    src = folder/"predictions.json"
    sig = src.with_suffix(".sha256")
    require(src.resolve() == src and sig.resolve() == sig and sha(src) == seal ==
            sig.read_text(encoding="ascii").strip(), "not_frozen")
    saved = json.loads(src.read_bytes())
    sources = p.versions()
    salt = p.sha256(p.canonical([sources, p.PARENT, METHODS])).hexdigest()
    require(saved["source"] == sources and saved["salt"] == salt
            and saved["methods"] == list(METHODS) and saved["parent"] == list(p.PARENT)
            and all(saved[k] == v for k,v in SCOPE.items()) and saved["pairs"] == 216,
            "scope_changed")
    original, graph, camera = p.controls()
    rows, first = saved["rows"], saved["observations"]
    require(first.keys() == rows.keys() == original.keys(), "denominator_changed")
    p.geometry(first)
    for key, row in rows.items():
        item = first[key]
        require(item == p.partition(folder, key, salt, "obs") and
                row == p.partition(folder, key, salt, "pose"), "record_changed")
        require(all(row[name] == original[key][name] for name in CONTROL)
                and item["axis"] == row["axis"] and item["why"] == row["choice"]["axis"],
                "reference_changed")
        if "dims" in row["refine"]:
            counts = item["counts"]
            require(counts["original"] == counts["dropped"] + counts["kept"]
                    and 0 <= counts["kept"] <= counts["original"] <= 480*640
                    and counts["support_source"] == "e97_reconstructed", "mask_counts")
        else:
            require(not item["counts"] and not item["precision"] and item["why"] == "no_original_model",
                    "hallucinated_proposal")
        for m in ("axis", *TRANSFER):
            require(p.tr.shape(row[m], camera) == row[m], "nonphysical")
            if row["choice"][m] != "used":
                require(row[m] == row["refine" if m == "axis" else "axis"], "fallback")
                continue
            require("dims" in row["refine"] and "dims" in row[m], "missing_candidate")
            if m in TRANSFER:
                cycles = p.fi.triangles(key, graph)
                members = {key} | {member for pair in cycles for member in pair}
                require(cycles and all(TRANSFER[m] in first[k]["precision"] for k in members),
                        "unwitnessed")
    require(sha(src) == seal and p.isolated(), "prediction_replaced")
    return rows, first


def report(rows, first):
    import grade
    require(Path(grade.__file__).resolve() == d.DRIVER/"grade.py", "scorer")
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
    controls = dict(axis="refine", **TRANSFER)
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
            for ref in sorted({controls[name], "refine"}):
                before = flags(ref)
                s["vs_"+ref] = {key:[int((~before[key] & x).sum()), int((before[key] & ~x).sum())]
                                for key, x in hits.items()}
        scores[name] = s
        print(name, s["counts"], s["max_side_p50_p90"], s.get("vs_refine", {}))
    for name, expected in zip(CONTROL, [(9, 4, 2), (10, 6, 2), (11, 4, 2)], strict=True):
        require(tuple(scores[name]["counts"][k] for k in ("sides", "four", "five")) == expected,
                "baseline_changed")
    summaries = [r["counts"] for r in first.values() if r["counts"]]
    require(len(summaries) == 19, "missing_observation")
    return dict(methods=scores, evidence={k:sum(a[k] for a in summaries)
                for k in ("original", "kept", "dropped", "first_only", "last_only", "few")})


def score(tag, seal):
    frozen = verify(tag, seal)
    data = report(*frozen)
    write(p.directory(tag)/"summary.json", dict(**SCOPE, input=seal, peak_mib=room(), **data))


if __name__ == "__main__":
    score(*sys.argv[1:])
