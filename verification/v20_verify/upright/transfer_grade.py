"""Grade only a sealed E97 development pass."""

from pathlib import Path
from argparse import ArgumentParser
import sys
import json
from hashlib import sha256

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "real_rim"))
import memory_guard as guard

if __name__ == "__main__":
    guard.restrict()
from transfer import first, d, require, version, ARMS, initial


def evaluate(name, seal):
    require(
        sys.flags.no_user_site
        and sys.dont_write_bytecode
        and first.ungraded()
        and d.np.__version__ == "1.26.4",
        "grader_only",
    )
    path = first.output(name)
    file = path / "prediction.json"
    require(
        file.resolve() == file
        and file.with_suffix(".sha256").resolve() == file.with_suffix(".sha256"),
        "unsafe_path",
    )
    payload = file.read_bytes()
    require(
        sha256(payload).hexdigest() == seal == file.with_suffix(".sha256").read_text("ascii").strip(),
        "seal",
    )
    data = json.loads(payload)
    require(
        version() == data["version"]
        and data["methods"] == list(ARMS)
        and data["accuracy_verified"] is False
        and data["development_only"]
        and len(data["rows"]) == 27,
        "source",
    )
    past = initial()["rows"]
    require(
        all(row["refine"] == past[key]["refine"] for key, row in data["rows"].items()),
        "baseline_changed",
    )
    guard.free()
    import grade

    require(Path(grade.__file__).resolve() == d.DRIVER / "grade.py", "unrecognised_grader")
    records = grade.evaluate(data["rows"], ARMS)
    rpt = grade.report(records, ARMS, details=False)
    item = {}
    for arm in ARMS:
        paired = [
            r
            for r in records
            if r["role"] != "empty" and all("rel_pct" in r[k] for k in ("refine", arm))
        ]
        if not paired:
            continue
        item[arm] = dict(n=len(paired))
        for name1 in ("pass_sides", "pass_all"):
            ok = [r for r in paired if name1 in r[arm] and name1 in r["refine"]]
            item[arm][name1] = [sum(bool(r[k][name1]) for r in ok) for k in ("refine", arm)]

        item[arm]["median"] = (
            d.np.median([[s[k]["rel_pct"][:4] for s in paired] for k in ("refine", arm)], axis=1)
            .round(3)
            .tolist()
        )
        print(arm, item[arm])
    require(file.read_bytes() == payload and data["version"] == version(), "changed")
    print(
        "SCORED",
        first.write(
            path / "summary.json",
            dict(sha=seal, comparison=item, report=rpt, held_out=False, accuracy_verified=False),
        ),
    )


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("name")
    p.add_argument("seal")
    evaluate(**vars(p.parse_args()))
