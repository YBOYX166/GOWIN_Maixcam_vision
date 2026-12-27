"""Score only a sealed surface experiment. One score per pose or triplet."""

from argparse import ArgumentParser
from pathlib import Path
from surface_predict import capture, sources, compare, require, rot, digest
from turn_grade import metric, score, summary


def report(label, seal):
    runs = capture(label, "geometry.json", seal)
    require(runs["source"] == sources(), "changed_surface_solver")
    if "review" in runs:
        from geometry_v11.v20 import airspace
        require(
            runs["review"] == {k.name: digest(k) for k in (
                Path(__file__).with_name("air_review.py"), Path(airspace.__file__)
            )},
            "changed_clearance",
        )
    if runs["mode"] == "rtl":
        scenes = [scene for scene, _, _ in compare.d.capture_plan()]
    else:
        scenes = [scene for trio, _, _ in rot.plan(runs["mode"]) for scene in trio]
    frames = [
        {k: score(scene, b) for k, b in item["branches"].items()}
        for scene, item in zip(scenes, runs["pixels"], strict=True)
    ]
    series = [
        {k: metric(scene, track) for k, track in row.items()}
        for scene, row in zip(scenes[: len(scenes) // 3 * 3 : 3], runs["tracks"], strict=True)
    ]
    out = {}
    for tag, items, key, base in (
        ("single", frames, "pass_all", "base"),
        ("multi", series, "four", "pair"),
    ):
        data = summary([dict(r, primary=r[base]) for r in items], list(items[0]), key)
        out[tag] = data
        for method, v in data.items():
            print(
                tag,
                method,
                *(v[t] for t in ("returned", "sides", "passed", "false")),
                v["gained"],
                v["lost"],
                v["p50"]
            )
    p = compare.folder_name(label) / "surface_score.json"
    print(
        "GRADE",
        rot.write(
            p,
            dict(
                mode=runs["mode"],
                totals=out,
                single=frames,
                multi=series,
                seal=seal,
                score_source=digest(Path(__file__)),
            ),
        ),
    )


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("label")
    p.add_argument("seal")
    args = p.parse_args()
    report(args.label, args.seal)
