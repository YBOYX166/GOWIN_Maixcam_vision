"""Score each arm; thresholds fixed by range before any observation."""

from turn_predict import generation, version, locked, ARMS, require, write, text, where, fingerprint
from lens_grade import errors
from pathlib import Path
from argparse import ArgumentParser


def score(label, sha):
    f = where(label) / "turns.json"
    require(fingerprint(f) == sha and f.resolve() == f, "unsealed")
    data = generation.read(f)
    require(
        data["version"] == version()
        and not data["physical"]
        and data["synthetic"]
        and not data["blind"],
        "source_changed",
    )
    control = locked(*data["parent"])
    ref = list(generation.design.script())[::4]
    results = []
    for factory, orig, trial in zip(ref, control["sets"], data["trials"], strict=True):
        study = {}
        for arm in ARMS:
            t = trial[arm]
            initial = orig[arm]["pivot"]
            baseline = initial.get("dims") if initial["compatible"] else None
            checked = t.get("checked_median", {}).get("dims")
            rigid = t.get("candidate", {}).get("dims")
            require(
                (checked is not None) == t["compatible"] and (rigid is None or checked is not None),
                "unconfirmed",
            )
            require(not baseline or not checked or baseline == checked, "baseline_mutated")
            row = {
                k: errors(factory, v)
                for k, v in (("old", baseline), ("checked", checked), ("rigid", rigid))
            }
            study[arm] = row
            print(
                factory.target_mm,
                arm,
                [(k, [round(n, 3) for n in o.get("errs", [])], o["passed"]) for k, o in row.items()],
            )
        results.append(study)
    out = where(label) / "turn_grade.json"
    write(out, text(dict(prediction=sha, grade=results, grader=fingerprint(Path(__file__)))))
    print("SCORE", fingerprint(out))


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("label")
    p.add_argument("sha")
    score(**vars(p.parse_args()))
