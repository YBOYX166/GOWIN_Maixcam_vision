"""Seal and grade independent native single-view candidates."""

from independent import io, source, locked
from material_grade import compare
from pathlib import Path
from argparse import ArgumentParser


def grade(out, seal):
    path = io.root(out) / "predictions.json"
    io.require(path.resolve() == path and seal == io.digest(path), "changed_prediction")
    raw = io.read(path)
    base = io.root(raw["suite"])
    _, _, start = io.validate(base)
    receipt = base / "receipts.json"
    io.require(
        raw["code"] == source()
        and io.digest(receipt) == raw["seal"]
        and io.read(receipt)["slots"] == raw["slots"]
        and start["cam"] == raw["cam"],
        "stale_pipeline",
    )
    truth = base / "custody/plan.json"
    io.require(io.digest(truth) == start["schedule_commit"], "changed_labels")
    plan = io.read(truth)
    limit = {1000: 1.5, 2000: 2.0, 3000: 3.0}[plan["tier"]]
    result = {}
    for mode in ("native", "polish"):
        negative = []
        metric = []
        for p, t in zip(raw["rows"], plan["slots"], strict=True):
            obj = t["object"]
            box = p[mode]["model"]
            if obj is None:
                negative.append(box is not None)
            else:
                metric.append(compare(obj, box, limit))
        io.require((len(negative), len(metric)) == (3, 9), "control_count")
        print(
            mode,
            "found, three, five",
            *[sum(x[k] for x in metric) for k in ("found", "three", "five")],
            "empty triggered",
            sum(negative)
        )
        result[mode] = dict(metric=metric, empty=negative)
    dest = path.with_name("score.json")
    locked.write(dest, io.text(dict(prediction=seal, code=io.digest(Path(__file__)), summary=result)))
    print("SCORES", io.digest(dest))


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("out")
    p.add_argument("seal")
    grade(**vars(p.parse_args()))
