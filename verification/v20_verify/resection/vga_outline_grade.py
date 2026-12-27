"""Post-seal E97 scoring, isolated from the geometric estimator."""

from argparse import ArgumentParser
from pathlib import Path

from vga_outline import d, sha, sources, baseline, require
import grade

require(Path(grade.__file__).resolve() == d.DRIVER / "grade.py", "wrong_grader")

ARMS = ("primary", "outline", "outline_first", "fill_only")


def report(name, seal):
    require(sha(d.path(name)) == seal, "different_prediction")
    item = d.read(name)
    controls, _ = baseline.control()
    require(
        item["sources"] == sources()
        and item["scope"] == "e97_dev"
        and not item["blind"]
        and not item["board"]
        and item["base"] == baseline.SOURCE
        and {k: t["primary"] for k, t in item["rows"].items()} == controls,
        "wrong_reference",
    )
    rows = grade.evaluate(item["rows"], ARMS)
    table = grade.report(rows, ARMS)
    before = [s["primary"]["pass_sides"] for s in rows if s["role"] != "empty"]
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
        "v20_outline_scores",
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
