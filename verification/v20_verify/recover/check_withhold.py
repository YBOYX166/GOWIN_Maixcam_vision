"""Independent analysis of the native, one-pose-hidden diagnostic."""

from argparse import ArgumentParser
from pathlib import Path
from angles import capture, rot, require, digest, compare, LOCKS
from withhold import version
from turn_grade import summary, score, metric


def evaluate(label, seal):
    result = capture(label, "reserved_view.json", seal)
    require(
        result["version"] == version()
        and result["source"] == LOCKS["native"]
        and len(result["records"]) == 12
        and len(result["controls"]) == 14,
        "experiment_changed",
    )
    scenes = [scene for scene, _, _ in compare.d.capture_plan()][:12]
    rows = []
    joints = []
    for j, (case, scene) in enumerate(zip(result["records"], scenes, strict=True)):
        require(case["ordinal"] == j, "bad_order")
        rows.append(dict(primary=score(scene, case["proposal"])))
        joints.append(dict(primary=metric(scene, case["joint"])))
    tables = {}
    for name, items, test in (("held", rows, "pass_all"), ("multi", joints, "four")):
        tables[name] = summary(items, ["primary"], test)["primary"]
        print(name, tables[name])
    bad = sum(s == "ok" for s in result["controls"].values())
    print("false confirmations", bad)
    print(
        "GRADE",
        rot.write(
            compare.folder_name(label) / "held_score.json",
            dict(
                graded=seal,
                tables=tables,
                false_accepts=bad,
                singles=rows,
                joints=joints,
                grader=digest(Path(__file__)),
            ),
        ),
    )
    require(not bad, "false_acceptance")


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("label")
    p.add_argument("seal")
    evaluate(**vars(p.parse_args()))
