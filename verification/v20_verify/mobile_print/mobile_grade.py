"""Post-seal E97 scoring, isolated from the geometric estimator."""

from argparse import ArgumentParser
from pathlib import Path

from mobile_fit import d, sha, sources as version, info, PREVIOUS, ARMS

require = d.require
import grade

require(Path(grade.__file__).resolve() == d.DRIVER / "grade.py", "wrong_grader")


def report(name, seal):
    require(sha(d.path(name)) == seal, "different_prediction")
    item = d.read(name)
    controls, _, _ = info.previous(*PREVIOUS)
    require(
        item["sources"] == version()
        and item["scope"] == "e97_dev"
        and not item["blind"]
        and not item["board"]
        and item["prior"] == list(PREVIOUS)
        and item["checked"] == 216
        and not item["publishable"]
        and not item["operator_confirmed"]
        and item["arms"] == list(ARMS)
        and {k: t["refine"] for k, t in item["rows"].items()} == controls,
        "wrong_reference",
    )
    rows = grade.evaluate(item["rows"], ARMS)
    table = grade.report(rows, ARMS)
    before = [s["refine"]["pass_sides"] for s in rows if s["role"] != "empty"]
    for key in ARMS[1:]:
        after = [s[key]["pass_sides"] for s in rows if s["role"] != "empty"]
        print(
            key,
            "gain",
            sum(b and not a for a, b in zip(before, after)),
            "loss",
            sum(a and not b for a, b in zip(before, after)),
        )
    d.save(
        "v20_mobile_scores",
        dict(
            scope="e97_dev",
            seal=seal,
            table=table,
            items=rows,
            grader={str(p.name): sha(p) for p in (Path(__file__), Path(grade.__file__))},
        ),
    )


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("name")
    p.add_argument("seal")
    a = p.parse_args()
    report(a.name, a.seal)
