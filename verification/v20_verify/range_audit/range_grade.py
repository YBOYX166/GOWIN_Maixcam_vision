"""Inspect developer ruler consistency only after metric plane observations are locked."""

from argparse import ArgumentParser
from pathlib import Path
from range_check import PREVIOUS, d, info, sha, np
import range_check as fitting
import grade


def grade_ranges(name, seal):
    d.require(sha(d.path(name)) == seal, "unsealed")
    x = d.read(name)
    d.require(
        x["version"] == sha(Path(fitting.__file__))
        and x["source"] == info.version()
        and x["scope"] == "e97_dev"
        and x["frames"] == 216
        and x["baseline"] == list(PREVIOUS)
        and not (x["publishable"] or x["blind"] or x["board"]),
        "scope",
    )
    models, _, cam = info.previous(*PREVIOUS)
    d.require(set(x["measures"]) == set(models), "partial")
    labels = grade.evaluate({k: {"refine": v} for k, v in models.items()}, ["refine"])
    results = []
    for row in labels:
        if row["role"] != "measured":
            continue
        model = models[row["source"]]
        planes = x["measures"][row["source"]].get("planes", [])
        record = dict(tier=row["tier"], faces=len(planes))
        if "dims" in model:
            corners = np.asarray(model["corners"])
            u = corners[1] - corners[0]
            u /= np.linalg.norm(u)
            r = np.asarray(model["xyz"]) - [cam["baseline_mm"] * 0.5, 0.0, 0.0]
            center = float(row["refine"]["truth"][4])
            record.update(
                implied_r=float(np.linalg.norm(r - u * (r @ u))),
                implied_h=float(-r @ u + model["dims"][2] / 2),
                reference=center,
            )
            if planes:
                face = max(planes, key=lambda f: f["inward"][0])
                record.update(
                    max_face_mm=face["distance"],
                    shifted_mm=face["inward"],
                    support=face["samples"],
                    discrepancy=float(face["inward"][0] - center),
                )
        results.append(record)
    d.require(len(results) == 10, "coverage")
    large = [a for a in results if a.get("discrepancy", 0) > 0]
    print(
        "measured",
        len(results),
        "with planar checks",
        sum(bool(x["faces"]) for x in results),
        "flagged",
        len(large),
    )

    for v in large:
        print(
            v["tier"],
            v["support"],
            round(v["reference"], 1),
            np.round(v["max_face_mm"], 1),
            round(v["discrepancy"], 1),
        )
    d.save(
        "v20_range_discrepancy",
        dict(
            source=seal,
            summaries=results,
            flagged=len(large),
            scope="e97_dev",
            grader=sha(Path(__file__)),
            board=False,
            blind=False,
        ),
    )


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("name")
    p.add_argument("seal")
    grade_ranges(**vars(p.parse_args()))
