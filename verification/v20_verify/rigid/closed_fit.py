"""Compare common-center resection on already accepted fixed-pivot turns."""

from argparse import ArgumentParser
from pathlib import Path
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "recover"))
import angles as a
from angles import compare, digest, require, rot, measure, hd
from geometry_v11.v20 import rigid
from geometry_v11.v20.recover import band


def files():
    others = [Path(rigid.__file__), Path(band.__file__), Path(__file__)]
    return dict(a.code(), **{p.relative_to(rot.d.core.ROOT).as_posix(): digest(p) for p in others})


def previous(name):
    return a.sealed(name, a.LOCKS[name])


def take(name, i, group):
    """Limit residency to six exposures, retain no mutable arrays."""
    pairs = []
    for j, r in enumerate(group):
        frames = a.get_frames(name, 3 * i + j, r["cam"], r["token"])
        pair = []
        for n in (3, 7):
            frame = frames[n].copy()
            frame.flags.writeable = False
            pair.append(frame)
        pairs.append(pair)
        del frames
    return tuple(zip(*pairs, strict=True))


def one(group, cam, training, validation, choice):
    models = [r["final"][tag] for r, tag in zip(group, choice["visits"], strict=True)]
    return rigid.refine(models, cam, training, validation, confirmed=True, fixed=True)


def compare_one(prior, name, i):
    group = prior["pixels"][3 * i : 3 * i + 3]
    matrix = [k["final"] for k in group]
    cam = group[0]["cam"]
    require(all(k["cam"] == cam for k in group), "calibration_changed")
    frozen = a.result(matrix, cam, False)
    require(frozen == prior["tracks"][i]["resection"], "different_control")
    choice = a.result(matrix, cam, True)
    d = dict(free=frozen, fixed=choice, joint=choice, reason="missing_fixed_confirmation")
    if choice["compatible"]:
        fit, check = take(name, i, group)
        start = perf_counter()
        try:
            joint = one(group, cam, fit, check, choice)
            d.update(joint=joint, reason="fitted")
        except measure.NUMERIC as exc:
            d["reason"] = str(exc)[:88]
        d["ms"] = round(1000.0 * (perf_counter() - start), 2)
        print(i, d["reason"], d["ms"], flush=True)
    return d


def run(name, out):
    rot.cv2.setNumThreads(1)
    root = compare.folder_name(out)
    require(not root.exists(), "output_exists")
    prior = previous(name)
    frozen = files()
    groups = [compare_one(prior, name, i) for i in range(len(prior["tracks"]))]
    require(frozen == files(), "changed_source")
    root.mkdir()
    print(
        "RIGID",
        out,
        rot.write(
            root / "rigid.json",
            hd._plain(
                dict(
                    name=name,
                    source=a.LOCKS[name],
                    terms=frozen,
                    groups=groups,
                    synthetic=True,
                    blind=False,
                    physical=False,
                )
            ),
        ),
        flush=True,
    )


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("name", choices=tuple(a.LOCKS))
    p.add_argument("out")
    run(**vars(p.parse_args()))
