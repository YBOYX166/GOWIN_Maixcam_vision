"""Measure full, fixed and independently refitted three-view outcomes."""

from argparse import ArgumentParser
from pathlib import Path
from angles import sealed, capture, code, compare, rot, require, digest, LOCKS
from turn_grade import summary, score, metric


def grade(label, sha):
    r = capture(label, "recovery.json", sha)
    source = r["source"]
    require(
        r["version"] == code()
        and r["parent"] == LOCKS[source]
        and r["synthetic"]
        and not r["accuracy_verified"],
        "changed_solver",
    )
    base = sealed(source, LOCKS[source])
    if source == "native":
        inputs = [v[0] for v in compare.d.capture_plan()]
    else:
        inputs = [s for g, _, _ in rot.plan(source) for s in g]
    singles = []
    for original, new, scene in zip(base["pixels"], r["singles"], inputs, strict=True):
        require(
            original["branches"]["resection"] == new["single"]
            and (not new["single"] or new["assisted"] == new["single"]),
            "changed_existing",
        )
        singles.append({k: score(scene, new[k]) for k in ("single", "assisted")})
    groups = []
    samples = inputs[: 3 * (len(inputs) // 3) : 3]
    for original, new, scene in zip(base["tracks"], r["tracks"], samples, strict=True):
        require(
            original["resection"] == new["free"]
            and (not new["pivot"]["compatible"] or new["assisted"] == new["pivot"]),
            "changed_track",
        )
        groups.append({k: metric(scene, new[k]) for k in ("free", "pivot", "assisted")})
    totals = {}
    for tag, rows, test, control in (
        ("single", singles, "pass_all", "single"),
        ("multi", groups, "four", "pivot"),
    ):
        results = summary([dict(v, primary=v[control]) for v in rows], tuple(rows[0]), test)
        totals[tag] = results
        for name, v in results.items():
            print(
                tag,
                name,
                *(v[k] for k in ("returned", "sides", "passed", "false", "gained", "lost", "p50"))
            )
    destination = compare.folder_name(label) / "evaluated.json"
    print(
        "GRADE",
        rot.write(
            destination,
            dict(
                mode=source,
                source=sha,
                totals=totals,
                singles=singles,
                tracks=groups,
                grader=digest(Path(__file__)),
            ),
        ),
    )


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("label")
    p.add_argument("sha")
    grade(**vars(p.parse_args()))
