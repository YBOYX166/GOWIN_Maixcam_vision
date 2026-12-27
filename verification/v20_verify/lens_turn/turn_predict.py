"""Fixed-turn comparison on separate, distorted optics."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter
import lens_predict as base
from lens_predict import hd, require, fingerprint, where, text, write, ROOT, ARMS, generation
from geometry_v11.v20 import turnset


def version():
    locks = base.sources()
    for package in (turnset, turnset.recover, turnset.rim, turnset.rigid, turnset.rigid.band):
        f = Path(package.__file__)
        locks[f.relative_to(ROOT).as_posix()] = fingerprint(f)
    locks[Path(__file__).relative_to(ROOT).as_posix()] = fingerprint(Path(__file__))
    return locks


def locked(name, seal):
    f = where(name) / "measure.json"
    require(f.resolve() == f and fingerprint(f) == seal, "wrong_snapshot")
    r = generation.read(f)
    require(
        r["synthetic"]
        and not r["physical"]
        and not r["blind"]
        and not r["calibrated_station"]
        and r["sources"] == base.sources(),
        "wrong_instrument",
    )
    return r


def run(raw, name, seal, out):
    directory = where(out)
    require(not directory.exists(), "choose_new_name")
    before = version()
    old = locked(name, seal)
    trials = []
    poses = []
    for i, images, cam, tag in base.load(raw, old["instrument"]):
        require(tag == old["poses"][i]["slot"] and cam == old["cam"], "delta")
        if i % 4 == 3:
            del images
            continue
        poses.append(images)
        if i % 4 == 2:
            group = old["poses"][i - 2 : i + 1]
            row = {}
            for arm in ARMS:
                start = perf_counter()
                chosen = [r[arm]["options"] for r in group]
                names = [r[arm]["anchor"] for r in group]
                outcome = turnset.resolve(poses, chosen, names, cam, confirmed=True, fixed=True)
                row[arm] = dict(outcome, ms=round(1000.0 * (perf_counter() - start), 3))
                print(
                    i // 4,
                    arm,
                    outcome["compatible"],
                    outcome["details"],
                    "candidate" in outcome,
                    flush=True,
                )
            trials.append(row)
            poses.clear()
    require(len(trials) == 2 and version() == before, "source_changed")
    directory.mkdir()
    artifact = directory / "turns.json"
    write(
        artifact,
        text(
            hd._plain(
                dict(
                    parent=(name, seal),
                    trials=trials,
                    version=before,
                    physical=False,
                    synthetic=True,
                    blind=False,
                )
            )
        ),
    )
    print("TURNS", out, fingerprint(artifact))


if __name__ == "__main__":
    p = ArgumentParser()
    for k in ("raw", "name", "seal", "out"):
        p.add_argument(k)
    run(**vars(p.parse_args()))
