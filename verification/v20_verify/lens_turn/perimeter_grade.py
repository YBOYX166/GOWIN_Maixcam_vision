"""External scorer for fixed predictions. All labeled observations and failures count."""

from argparse import ArgumentParser
from pathlib import Path
from lens_grade import pose
from lens_predict import text, write, fingerprint, where, generation, require, ROOT
from geometry_v11.v20 import hd_probe


def data_locked(raw, name, sha):
    path = where(name) / "measure.json"
    require(path.resolve() == path and fingerprint(path) == sha, "prediction receipt")
    f = generation.read(path)
    src, _, _ = generation.check(raw)
    require(
        f["synthetic"]
        and not f["physical"]
        and not f["blind"]
        and not f["calibrated_station"]
        and not f["using_reference"]
        and not f["accuracy_verified"],
        "boundaries",
    )
    require(
        fingerprint(src / "receipts.json") == f["instrument"]
        and [i["slot"] for i in f["poses"]] == generation.read(src / "receipts.json")["slots"],
        "different inputs",
    )
    require(
        all(
            (ROOT / k).resolve().is_relative_to(ROOT) and fingerprint(ROOT / k) == v
            for k, v in f["sources"].items()
        ),
        "source_changed",
    )
    require(len(f["poses"]) == 8 and set(f["arms"]) == set(f["vertices"]), "incomplete")
    for arm in f["arms"]:
        for row, corners in zip(f["poses"], f["vertices"][arm], strict=True):
            box = row[arm]["model"]
            if box is None:
                require(corners is None, "unscored geometry")
            else:
                require(not box["accuracy_verified"] and box["corners"] == corners, "unverified")
                hd_probe.geometry(box, f["cam"])
    return f


def grade(raw, name, sha):
    d = data_locked(raw, name, sha)
    known = list(generation.design.script())
    table = {}
    for arm in d["arms"]:
        row = [pose(t, s[arm]["model"]) for t, s in zip(known, d["poses"], strict=True)]
        test = [item for item in row if "estimated" in item]
        table[arm] = row
        print(
            arm,
            "visits",
            sum(a["estimated"] for a in test),
            "lwh",
            sum(a.get("sides", False) for a in test),
            "strict",
            sum(a["passed"] for a in test),
            "empty",
            sum(a.get("false_detection", False) for a in row),
        )
        if arm in ("perimeter", "acquire"):
            print([[round(x, 2) for x in a.get("errs", ())] for a in test])
    out = where(name) / "perimeter_grade.json"
    write(out, text(dict(receipt=sha, scores=table, grader=fingerprint(Path(__file__)))))
    print("PERIMETER_GRADE", fingerprint(out))


if __name__ == "__main__":
    a = ArgumentParser()
    for arg in ["raw", "name", "sha"]:
        a.add_argument(arg)
    grade(**vars(a.parse_args()))
