"""Only run in a new process AFTER sealing the 8+3 development estimates."""

from displaced import sources, io, locked
from argparse import ArgumentParser
from pathlib import Path
from material_grade import compare
from print_grade import pose
import numpy as np


def checked(item, cam):
    if not item["accepted"]:
        io.require("views" not in item, "rejected_view")
        return None
    io.require(
        item["diagnostic_only"]
        and not item["accuracy_verified"]
        and not item["identity_verified"]
        and not item["shared_center"],
        "wrong_evidence",
    )
    views = item["views"]
    io.require(len(views) == 3 and len(item["detail"]["print_check"]) >= 4, "missing_angle")
    checked = [locked.fp.hd_probe.geometry(x, cam) for x in views]
    for a, b in zip(views, checked, strict=True):
        io.require(
            all(np.allclose(a[k], b[k]) for k in ("xyz", "dims", "volume_cm3", "rig_range_mm"))
            and np.allclose(b["dims"], views[0]["dims"]),
            "mixed_projection",
        )
    return checked


def score(out, seal, *, source_check=sources):
    file = io.root(out) / "triad.json"
    io.require(file.resolve() == file and io.digest(file) == seal, "receipt_changed")
    test = io.read(file)
    io.require(
        test["synthetic"]
        and not test["blind"]
        and not test["physical"]
        and test["versions"] == source_check(),
        "changed_estimator",
    )
    name = test["suite"]
    if test["lens"]:
        path, _, _ = locked.driver.check(name)
    else:
        path = io.root(name)
    io.require(
        io.digest(path / "receipts.json") == test["source"]
        and io.read(path / "receipts.json")["slots"] == test["slots"],
        "different_inputs",
    )
    if test["lens"]:
        truth = list(locked.driver.design.script())
    else:
        _, _, head = io.validate(path)
        io.require(
            head["cam"] == test["cam"]
            and io.read(path / "receipts.json")["initial"] == io.digest(path / "start.json"),
            "camera",
        )
        key = path / "custody/plan.json"
        io.require(io.digest(key) == head["schedule_commit"], "invalid_label_seal")
        plan = io.read(key)
        limit = {1000: 1.5, 2000: 2.0, 3000: 3.0}[plan["tier"]]
    rows = []
    for j, (item, neg) in enumerate(zip(test["poses"], test["empty"], strict=True)):
        m = checked(item, test["cam"])
        seeds = [a["model"] for a in item["seeds"]]
        io.require(len(seeds) == 3, "incomplete_single_pass")
        if test["lens"]:
            ref = truth[4 * j : 4 * j + 4]
            same = True
            kind = str(ref[0].target_mm)

            def grade(i, model):
                a = pose(ref[i], model)
                return dict(found=model is not None, five=a["passed"], errors=a.get("errs", []))

        else:

            tag = plan["groups"][j]
            kind = tag["material"]
            ref = [it["object"] for it in plan["slots"][4 * j : 4 * j + 4]]
            same = len({it["identity"] for it in ref[:3]}) == 1
            io.require(
                tag["group"] == j and same == tag["same_object"] and ref[3] is None, "wrong_index"
            )

            def grade(i, model):
                return compare(ref[i], model, limit)

        checks = [grade(k, model) for k, model in enumerate(seeds)]
        joint = [grade(i, None if m is None else m[i]) for i in range(3)] if same else []
        passed = same and all(a["five"] for a in joint)
        false_empty = neg["model"] is not None
        danger = bool(not same and m is not None)
        safe = not item["continuity"]["additional_veto"]
        ok = bool(m is not None and item["legacy_ok"])
        print(
            kind,
            "single / pass",
            sum(a["found"] for a in checks),
            sum(a["five"] for a in checks),
            "joint",
            passed,
            "wrong",
            danger,
            "false positive",
            false_empty,
            "legacy",
            ok,
            "identity screen",
            safe,
        )
        if same and m is not None:
            print("joint max errors", np.round(np.max([e["errors"] for e in joint], axis=0), 3))
        rows.append(
            dict(
                label=kind,
                same=same,
                single=checks,
                joint=joint,
                five=passed,
                merged_wrongly=danger,
                false_empty=false_empty,
                legacy=ok,
                compatible=safe,
                reason=item["reason"],
            )
        )
    io.require(4 * len(rows) == len(test["slots"]), "partial")
    dest = file.with_name("score.json")
    locked.write(
        dest,
        io.text(
            locked.hd._plain(dict(measurement=seal, grader=io.digest(Path(__file__)), summary=rows))
        ),
    )
    print("SCORES", io.digest(dest))


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("out")
    p.add_argument("seal")
    score(**vars(p.parse_args()))
