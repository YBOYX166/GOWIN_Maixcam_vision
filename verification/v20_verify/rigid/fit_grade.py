"""Compare after finishing all numerical fits. Never read images or device state."""

from argparse import ArgumentParser
from pathlib import Path
from closed_fit import a, previous, rot, compare, require, files, digest
from turn_grade import summary, metric


def report(out, seal):
    trial = a.capture(out, "rigid.json", seal)
    name = trial["name"]
    base = previous(name)
    require(
        trial["terms"] == files() and trial["source"] == a.LOCKS[name] and trial["synthetic"],
        "changed_trial",
    )
    if name == "native":
        cases = [s for s, _, _ in compare.d.capture_plan()][:12:3]
    else:
        cases = [r[0] for r, _, _ in rot.plan(name)]
    rows = []
    for origin, row, scene in zip(base["tracks"], trial["groups"], cases, strict=True):
        require(
            row["free"] == origin["resection"]
            and (
                row["joint"] == row["fixed"]
                or (row["reason"] == "fitted" and row["fixed"]["compatible"])
            ),
            "control_changed",
        )
        rows.append({k: metric(scene, row[k]) for k in ("free", "fixed", "joint")})
    results = summary([dict(r, primary=r["fixed"]) for r in rows], tuple(rows[0]), "four")
    for k, v in results.items():
        print(
            k,
            *(v[n] for n in ("returned", "sides", "passed", "false", "gained", "lost", "p50", "p90"))
        )
    print(
        "SCORE",
        rot.write(
            compare.folder_name(out) / "fit_grade.json",
            dict(origin=seal, stats=results, rows=rows, grader=digest(Path(__file__))),
        ),
    )


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("out")
    p.add_argument("seal")
    report(**vars(p.parse_args()))
