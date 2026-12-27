"""One pass from decoded native synthetic streams. No crop or oracle values."""

from argparse import ArgumentParser
from pathlib import Path
import sys
from time import perf_counter

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "lens_turn"))
import lens_predict as lp
from lens_predict import generation as driver, require, where, write, fingerprint, text, hd, ROOT
from geometry_v11.v20 import faceprint as fp, perimeter
import cv2

cv2.setNumThreads(1)


def version():
    locks = lp.sources()
    for pkg in [fp, fp.rigid, fp.turnset, fp.turnset.recover, perimeter]:
        for x in Path(pkg.__file__).parent.glob("*.py"):
            locks[x.relative_to(ROOT).as_posix()] = fingerprint(x)
    locks[Path(__file__).relative_to(ROOT).as_posix()] = fingerprint(Path(__file__))
    return locks


def execute(source):
    assignments = []
    empty = []
    scans = []
    receipts = []
    for i, frames, cam, tag in source:
        require(i == len(receipts) and tag not in receipts, "repeated_or_missing_slot")
        if i:
            require(cam == fixed_cam, "different_instrument")
        else:
            fixed_cam = cam
        receipts.append(tag)
        if i % 4 == 3:
            # Delay negative control until the 3-visit solve has been sealed in memory.
            control = perimeter.propose(frames, cam, None)["acquire"]
            empty.append(control)
            del frames
            continue
        scans.append(frames)
        if i % 4 != 2:
            continue
        start = perf_counter()
        outcome = fp.estimate(scans, cam, confirmed=True, fixed=True)
        elapsed = round(1000.0 * (perf_counter() - start), 3)
        assignments.append(dict(outcome, ms=elapsed))
        print("GROUP", i // 4, outcome["reason"], elapsed, flush=True)
        scans.clear()
        del frames
    require(
        len(assignments) > 0 and len(assignments) == len(empty) and not scans, "incomplete_sequence"
    )
    return dict(poses=assignments, empty=empty, slots=receipts, cam=fixed_cam)


def predict(raw, seal, out):
    dest = where(out)
    require(not dest.exists() and "lens_grade" not in sys.modules, "fresh_process")
    before = version()
    result = execute(lp.load(raw, seal))
    require(len(result["slots"]) == 8 and before == version(), "wrong_suite")
    dest.mkdir()
    path = dest / "triad.json"
    write(
        path,
        text(
            hd._plain(
                dict(
                    raw=raw,
                    source=seal,
                    versions=before,
                    physical=False,
                    blind=False,
                    synthetic=True,
                    **result
                )
            )
        ),
    )
    print("PREDICT", out, fingerprint(path))


if __name__ == "__main__":
    a = ArgumentParser()
    for arg in ["raw", "seal", "out"]:
        a.add_argument(arg)
    predict(**vars(a.parse_args()))
