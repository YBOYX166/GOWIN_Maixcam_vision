"""Independently score every absence, including those still unresolved."""

from argparse import ArgumentParser
from pathlib import Path
import rim_test as experiment
from angles import capture, compare, digest, require, rot
from turn_grade import summary, score, metric


def grade(label, sha):
    x = capture(label, "rim.json", sha)
    name = x["source"]
    require(x["code"] == experiment.version() and x["synthetic"], "changed_experiment")
    original, old = experiment.previous(name, x["parent"])
    native = name == "native"
    if native:
        scenes = [r[0] for r in compare.d.capture_plan()][:12]
        prior = old["records"]
        poses = [r["proposal"] for r in prior]
        tracks = [r["joint"] for r in prior]
        trials = scenes
    else:
        scenes = [o for triplet, _, _ in rot.plan(name) for o in triplet]
        poses = [r["assisted"] for r in old["singles"]]
        tracks = [r["assisted"] for r in old["tracks"]]
        trials = scenes[::3]
    updated = list(poses)
    series = []
    for i, (record, base, scene) in enumerate(zip(x["rows"], tracks, trials, strict=True)):
        if record.get("proposal"):
            j = record["ordinal"]
            require(
                (j if native else j // 3) == i
                and not base["compatible"]
                and poses[j] is None
                and record["audit"]["reason"] == "ok"
                and record["joint"]["compatible"],
                "unqualified_replacement",
            )
            updated[j] = record["proposal"]
        else:
            require(record["joint"] == base, "unknown_change")
        series.append(dict(primary=metric(scene, base), rim=metric(scene, record["joint"])))
    images = [
        dict(primary=score(scene, a), rim=score(scene, b))
        for scene, a, b in zip(scenes, poses, updated, strict=True)
    ]
    totals = {}
    for title, v, key in [("poses", images, "pass_all"), ("joint", series, "four")]:
        totals[title] = t = summary(v, ["primary", "rim"], key)
        for k, w in t.items():
            print(
                title,
                k,
                *(w[n] for n in ("returned", "sides", "passed", "false", "gained", "lost", "p50"))
            )
    bad = sum(k == "ok" for k in x["rejections"].values())
    require(len(x["rejections"]) == (14 if native else 0), "missing_controls")
    print(
        "GRADE",
        rot.write(
            compare.folder_name(label) / "rim_score.json",
            dict(
                totals=totals,
                seal=sha,
                images=images,
                series=series,
                negative_failed=bad,
                grader=digest(Path(__file__)),
            ),
        ),
    )
    require(not bad, "negative_control")


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("label")
    p.add_argument("sha")
    grade(**vars(p.parse_args()))
