"""Development 8+3 sweeps, with independent physical positions."""

from argparse import ArgumentParser
import sys
from time import perf_counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "translation"))
sys.path.insert(0, str(HERE.parent / "edgephoto"))
import edge_predict as control
from evaluate import stream, io, locked
from geometry_v11.v20 import extent, edge_blend


def sources():
    pairs = control.sources()
    for path in [
        Path(__file__),
        Path(extent.__file__),
        Path(edge_blend.__file__),
        HERE / "grade_blend.py",
        HERE.parent / "translation/verify.py",
    ]:
        pairs[path.relative_to(locked.ROOT).as_posix()] = io.digest(path)
    return pairs


def execute(source, solver):
    inputs = []
    controls = []
    records = []
    visit = []
    for i, frames, c, tag in source:
        io.require(i == len(inputs) and tag not in inputs, "wrong_sequence")
        if i == 0:
            cam = c
        io.require(c == cam, "instrument_change")
        inputs.append(tag)
        if i % 4 == 3:
            controls.append(solver.acquire(frames, cam))
            continue
        visit.append(frames)
        if len(visit) == 3:
            t = perf_counter()
            r = solver.estimate(visit, cam, confirmed=True, same_support=True)
            visit.clear()
            elapsed = round((perf_counter() - t) * 1000, 2)
            records.append(dict(r, ms=elapsed))
            print(
                "group",
                len(records),
                [it.get("excluded_seam_px", it["reason"]) for it in r["seeds"]],
                r["reason"],
                r["continuity"]["reason"],
                "ms",
                elapsed,
                flush=True,
            )
    io.require(len(records) > 0 and len(controls) == len(records) and not visit, "partial_run")
    return dict(poses=records, empty=controls, slots=inputs, cam=cam)


def predict(name, seal, output, lens=False):
    dest = io.root(output)
    io.require(
        not dest.exists()
        and all(
            x not in sys.modules for x in ("material_grade", "recipe", "radiance", "stage", "score")
        ),
        "fresh_process",
    )
    before = sources()
    sequence = locked.lp.load(name, seal) if lens else stream.frames(name, seal)
    result = execute(sequence, edge_blend.Bound(control.chart()))
    io.require(len(result["slots"]) == (8 if lens else 12) and before == sources(), "incomplete")
    value = dict(
        suite=name,
        contract="moving",
        raw_grid=control.GRID,
        source=seal,
        versions=before,
        synthetic=True,
        physical=False,
        blind=False,
        lens=lens,
        **result
    )
    dest.mkdir()
    path = dest / "triad.json"
    locked.write(path, io.text(locked.hd._plain(value)))
    print("MEASUREMENT", output, io.digest(path))


if __name__ == "__main__":
    p = ArgumentParser()
    for key in ("name", "seal", "output"):
        p.add_argument(key)
    p.add_argument("--lens", action="store_true")
    predict(**vars(p.parse_args()))
