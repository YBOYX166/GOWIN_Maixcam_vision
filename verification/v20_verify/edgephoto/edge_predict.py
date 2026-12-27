"""Prediction only. Never import a renderer, grader or data labels."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from time import perf_counter
import sys

from diagnostic import chart, ep, stream, SEAL, GRID, HERE, np

sys.path.insert(0, str(HERE.parent/"translation"))
import displaced
from displaced import io, locked


def sources():
    stamps = displaced.sources()
    for path in [*HERE.glob("*.py"), *Path(ep.__file__).parent.glob("*.py")]:
        stamps[path.relative_to(locked.ROOT).as_posix()] = io.digest(path)
    return stamps


def execute(mode):
    io.require(mode in ("pivot", "moving"), "choose_a_contract")
    shots, records, empty, stamps = [], [], [], []
    observe = ep.Bound(chart())
    all_seeds, times = [], []
    # Only this named, authenticated development stream may be opened.
    for i, frames, c, tag in stream.frames("material_ready", SEAL):
        io.require(i == len(stamps) and tag not in stamps, "order")
        if not stamps:
            cam = c
        io.require(c == cam, "camera")
        stamps.append(tag)
        # Preserve the protocol's independent controls. They undergo
        # the same single-burst measurement; never subtract an empty image.
        if i % 4 == 3:
            empty.append(observe.acquire(frames, c))
        else:
            shots.append(frames)
        if len(shots) == 3:
            start = perf_counter()
            r = observe.estimate(shots, c, confirmed=True, fixed=mode == "pivot",
                                 same_support=mode == "moving")
            times.append((perf_counter()-start)*1000.)
            records.append(dict(r, ms=round(times[-1], 2)))
            all_seeds.extend(r["seeds"])
            shots.clear()
    io.require(len(stamps) == 12 and not shots and len(records) == len(empty) == 3, "incomplete")
    print("seed", Counter(s["reason"] for s in all_seeds),
          "legacy", sum(s.get("legacy_ok", False) for s in all_seeds),
          "roof", sum(s.get("window", {}).get("roof_visible_support", False) for s in all_seeds))
    print("controls", Counter(e["reason"] for e in empty))
    print("trios", Counter(r["reason"] for r in records),
          "optical check", Counter(r["continuity"]["reason"] for r in records),
          "time ms", np.round(times, 1))
    print("shifts px", np.round([s["detail"]["shift_px"] for s in all_seeds
                                  if "shift_px" in s["detail"]], 3))
    return dict(suite="material_ready", source=SEAL, synthetic=True, physical=False, blind=False,
                lens=False, raw_grid=GRID, contract=mode, poses=records, empty=empty, slots=stamps,
                cam=cam)


def predict(mode, output=None):
    forbidden = {"material_grade", "recipe", "radiance", "stage", "score", "print_grade"}
    io.require(not forbidden.intersection(sys.modules), "separate_process")
    if output is not None:
        dest = io.root(output)
        io.require(not dest.exists(), "fresh_destination")
    before = sources()
    pack = execute(mode)
    io.require(not forbidden.intersection(sys.modules) and before == sources(), "source_changed")
    if output is None:
        print("DIAGNOSTIC ONLY, no output file")
        return
    dest.mkdir()
    p = dest / "triad.json"
    locked.write(p, io.text(locked.hd._plain(dict(versions=before, **pack))))
    print("MEASUREMENT", output, io.digest(p))


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("mode", choices=("pivot", "moving"))
    parser.add_argument("--output")
    predict(**vars(parser.parse_args()))
