"""Score only a sealed aggregate. Visits are not counted as independent cartons."""

from argparse import ArgumentParser
from pathlib import Path
from print_predict import version, driver, require, where, write, text, fingerprint, fp
from lens_grade import pose
import numpy as np


def checked(test, cam):
    if not test["accepted"]:
        require("views" not in test, "rejected_view")
        return None
    require(test["accuracy_verified"] is False and test["diagnostic_only"], "status")
    check = test["views"]
    require(len(check) == 3 and len(test["detail"]["print_check"]) >= 4, "partial")
    for box in check:
        model = fp.hd_probe.geometry(box, cam)
        require(
            np.allclose(model["rig_range_mm"], box["rig_range_mm"])
            and np.allclose(check[0]["xyz"], box["xyz"])
            and np.allclose(check[0]["dims"], box["dims"]),
            "not_one_body",
        )
    return check[0]


def grade(out, seal):
    path = where(out) / "triad.json"
    require(fingerprint(path) == seal and path.resolve() == path, "prediction_receipt")
    r = driver.read(path)
    require(
        r["synthetic"] and not r["physical"] and not r["blind"] and r["versions"] == version(),
        "wrong_instrument",
    )
    root, _, _ = driver.check(r["raw"])

    require(
        fingerprint(root / "receipts.json") == r["source"]
        and driver.read(root / "receipts.json")["slots"] == r["slots"],
        "mismatched_inputs",
    )
    entries = []
    labelled = list(driver.design.script())
    for t, group, n in zip(range(0, 8, 4), r["poses"], r["empty"], strict=True):
        joint = checked(group, r["cam"])
        triad = pose(labelled[t], joint)
        single = [pose(labelled[t + i], box["model"]) for i, box in enumerate(group["seeds"])]
        require(len(single) == 3, "missing_control")
        negative = pose(labelled[t + 3], n["model"])
        print(
            labelled[t].target_mm,
            "seeds",
            sum(s["passed"] for s in single),
            "triad",
            triad["passed"],
            np.round(triad.get("errs", []), 4),
            "false positive",
            negative["false_detection"],
        )
        entries.append(dict(individual=single, triad=triad, negative=negative))
    report = where(out) / "print_grade.json"
    write(report, text(dict(receipt=seal, grader=fingerprint(Path(__file__)), results=entries)))
    print("GRADE", fingerprint(report))


if __name__ == "__main__":
    a = ArgumentParser()
    a.add_argument("out")
    a.add_argument("seal")
    grade(**vars(a.parse_args()))
