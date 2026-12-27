"""Read the synthetic schedule only after the predictions are sealed.

Score all independent visits. Mismatched cartons must not be pooled.
"""

from argparse import ArgumentParser
from pathlib import Path
from material_predict import io, locked, sources
from print_grade import checked
import numpy as np


def compare(obj, model, limit):
    if model is None:
        return dict(found=False, three=False, five=False)
    ref = np.array([*obj["dims"], obj["volume_cm3"], obj["rig_range_mm"]])
    got = np.array([*model["dims"], model["volume_cm3"], model["rig_range_mm"]])
    errs = 100.0 * np.abs(got / ref - 1.0)
    return dict(
        found=True,
        errors=errs.tolist(),
        three=bool(errs[:3].max() < limit),
        five=bool(errs.max() < limit),
    )


def grade(out, seal):
    file = io.root(out) / "triad.json"
    io.require(io.digest(file) == seal, "prediction_changed")
    trial = io.read(file)
    io.require(
        trial["synthetic"]
        and not trial["blind"]
        and not trial["physical"]
        and trial["versions"] == sources(),
        "wrong_version",
    )
    inbox = io.root(trial["suite"])
    receipt = inbox / "receipts.json"
    _, _, header = io.validate(inbox)
    io.require(
        io.digest(receipt) == trial["source"] and io.read(receipt)["slots"] == trial["slots"],
        "different_stream",
    )
    io.require(
        header["cam"] == trial["cam"]
        and io.read(receipt)["initial"] == io.digest(inbox / "start.json"),
        "camera",
    )
    plan = inbox / "custody" / "plan.json"
    io.require(io.digest(plan) == header["schedule_commit"], "bad_truth_commit")
    labels = io.read(plan)
    limit = {1000: 1.5, 2000: 2.0, 3000: 3.0}[labels["tier"]]
    table = []
    for key, res, negative in zip(labels["groups"], trial["poses"], trial["empty"], strict=True):
        j = key["group"]
        targets = [row["object"] for row in labels["slots"][4 * j : 4 * j + 4]]
        io.require(j == len(table) and all(targets[:3]) and targets[3] is None, "schedule_order")
        same = len({v["identity"] for v in targets[:3]}) == 1

        io.require(same == key["same_object"], "identity_flag")
        one = [
            compare(obj, obs["model"], limit)
            for obj, obs in zip(targets[:3], res["seeds"], strict=True)
        ]
        combined = checked(res, trial["cam"])
        result = [compare(obj, combined, limit) for obj in targets[:3]] if same else []
        line = dict(
            material=key["material"],
            same=same,
            single=one,
            joint=result,
            merged_wrongly=not same and res["accepted"],
            reason=res["reason"],
            false_empty=negative["model"] is not None,
            joint_pass=(all(a["five"] for a in result) if same else None),
        )
        table.append(line)
        print(
            line["material"],
            "independent found/LWH/all",
            *[sum(a[x] for a in one) for x in ("found", "three", "five")],
            res["reason"],
            "all",
            line["joint_pass"],
            "wrong group",
            line["merged_wrongly"],
            "empty",
            line["false_empty"]
        )
        if result and res["accepted"]:
            print("worst", np.round(np.max([r["errors"] for r in result], axis=0), 3))
    io.require(len(table) == 3, "partial")
    dest = file.with_name("material_grade.json")
    locked.write(
        dest,
        io.text(
            dict(source=seal, grade=io.digest(Path(__file__)), summary=table, tier=labels["tier"])
        ),
    )
    print("SCORES", io.digest(dest))


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("out")
    p.add_argument("seal")
    grade(**vars(p.parse_args()))
