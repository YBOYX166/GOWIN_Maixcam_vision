"""Score only sealed synthetic optics and geometry; no labels enter pose fitting."""

from argparse import ArgumentParser
import json
from pathlib import Path
from lens_predict import ARMS, write, text, require, np, sources, fingerprint, where, generation


def errors(truth, dims, distance=None):
    if dims is None:
        return dict(estimated=False, passed=False)
    size = truth.lengths
    values = [*dims, np.prod(dims)]
    reference = [*size, np.prod(size)]
    if distance is not None:
        values.append(distance)
        reference.append(truth.target_mm)
    err = 100.0 * np.abs(np.asarray(values) / reference - 1.0)
    limit = {2000: 2.0, 3000: 3.0}[truth.target_mm]
    return dict(
        estimated=True,
        errs=err.tolist(),
        sides=bool(err[:3].max() < limit),
        passed=bool(err.max() < limit),
    )


def pose(truth, model):
    if truth.empty:
        return dict(false_detection=model is not None)
    if model is None:
        return errors(truth, None)
    return errors(truth, model["dims"], model["rig_range_mm"])


def grade(raw, name, sha):
    root = where(name)
    path = root / "measure.json"
    require(path.resolve() == path and fingerprint(path) == sha, "measurement receipt")
    m = json.loads(path.read_bytes())
    require(
        len(m["poses"]) == 8
        and len(m["sets"]) == 2
        and m["synthetic"]
        and not m["physical"]
        and not m["blind"]
        and not m["calibrated_station"]
        and sources() == m["sources"],
        "provenance",
    )
    source, _, _ = generation.check(raw)
    ratings = source / "receipts.json"
    require(
        m["instrument"] == fingerprint(ratings)
        and json.loads(ratings.read_bytes())["slots"] == [r["slot"] for r in m["poses"]],
        "changed scenes",
    )
    known = list(generation.design.script())
    single = []
    multi = []
    for i, (truth, row) in enumerate(zip(known, m["poses"], strict=True)):
        entry = dict(tier=truth.target_mm, angle=truth.rotation, negative=truth.empty)
        for arm in ARMS:
            entry[arm] = {k: pose(truth, row[arm][k]) for k in ("model", "fit")}
        single.append(entry)

    for scene, group in zip(known[::4], m["sets"], strict=True):
        multi.append(
            {
                arm: {
                    k: errors(scene, h.get("dims") if h["compatible"] else None)
                    for k, h in group[arm].items()
                }
                for arm in ARMS
            }
        )
    for arm in ARMS:
        for k in ("fit", "model"):
            obs = [v[arm][k] for v in single if not v["negative"]]
            fake = sum(s[arm][k]["false_detection"] for s in single if s["negative"])
            print(
                arm,
                k,
                "of six",
                sum(v["estimated"] for v in obs),
                sum(v.get("sides", False) for v in obs),
                sum(v["passed"] for v in obs),
                "false",
                fake,
            )
        for mode in ("free", "pivot"):
            obs = [r[arm][mode] for r in multi]
            print(
                arm, mode, "of two", sum(v["estimated"] for v in obs), sum(v["passed"] for v in obs)
            )
    out = root / "scores.json"
    write(out, text(dict(source=sha, grader=fingerprint(Path(__file__)), single=single, multi=multi)))
    print("GRADE", fingerprint(out))


if __name__ == "__main__":
    p = ArgumentParser()
    for k in ("raw", "result", "seal"):
        p.add_argument(k)
    a = p.parse_args()
    grade(a.raw, a.result, a.seal)
