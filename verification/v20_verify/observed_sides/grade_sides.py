"""Independently grade the immutable E97 development predictions, all 27."""
from collections import Counter
from pathlib import Path
import json
import sys

import predict_sides as p
from predict_sides import np, sha, require, room, d, write, BRANCHES, METHODS, CONTROL, SCOPE


def verify(tag, seal):
    require(sys.flags.no_user_site and np.__version__ == "1.26.4" and p.parent.isolated(), "grading_env")
    room()
    folder = p.directory(tag)
    src = folder/"predictions.json"
    sig = src.with_suffix(".sha256")
    require(src.resolve() == src and sig.resolve() == sig and sha(src) == seal ==
            sig.read_text(encoding="ascii").strip(), "not_frozen")
    data = json.loads(src.read_bytes())
    old, _, cam = p.parent.controls()
    sources = p.versions()
    salt = p.token(sources)
    require(data["salt"] == salt and data["source"] == sources and data["pairs"] == 216
            and data["parent"] == list(p.PARENT) and data["methods"] == list(METHODS)
            and all(data[k] == v for k,v in SCOPE.items()), "source_changed")
    rows = data["rows"]
    require(rows.keys() == old.keys(), "denominator_changed")
    for uid, row in rows.items():
        require(row == p.partition(folder, uid, salt, "pose"), "replaced_row")
        require(all(row[k] == old[uid][k] for k in CONTROL), "changed_control")
        for k in BRANCHES:
            require(p.tr.shape(row[k], cam) == row[k], "nonphysical")
            if row["choice"][k] != "used":
                require(row[k] == row["refine"], "fallback")
                continue
            require("dims" in row[k] and "dims" in row["refine"] and row["optical"] is True,
                    "no_original")
            if k == "fixed_volume":
                require(np.isclose(np.prod(row[k]["dims"]), np.prod(row["refine"]["dims"]),
                        rtol=1.e-10, atol=0.), "changed_volume")
            else:
                a = row["checks"]
                require(a["physical"] and a["two_faces"] and a["coherent_scale"] and
                        max(a["right_drift_px"], a["max_residual_px"]) <= p.opt.MAX_DRIFT and
                        len(a["blocks"]) == 3 and sum(i >= 4 for i in a["blocks"]) >= 2,
                        "missing_support")
    require(sha(src) == seal and p.versions() == sources and p.parent.isolated(), "changed_input")
    return rows


def report(rows):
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
    controls = {k:"refine" for k in BRANCHES}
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
    for name, expected in zip(CONTROL, [(9, 4, 2), (10, 6, 2), (11, 4, 2)], strict=True):
        require(tuple(scores[name]["counts"][k] for k in ("sides", "four", "five")) == expected,
                "baseline_changed")
    return dict(methods=scores, optical_solves=sum(row["optical"] for row in rows.values()),
                checks={key:sum(row["checks"].get(key, False) for row in rows.values())
                        for key in ("two_faces", "coherent_scale", "physical")})


def score(tag, seal):
    data = report(verify(tag, seal))
    write(p.directory(tag)/"summary.json", dict(**SCOPE, input=seal, peak_mib=room(), **data))


if __name__ == "__main__":
    score(*sys.argv[1:])
