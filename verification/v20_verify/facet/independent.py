"""Record both arms once per input. No independent GT reader."""

from pathlib import Path
from time import perf_counter
from argparse import ArgumentParser
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "material_set"))
from material_predict import frames, sources as base, io, locked
from geometry_v11.v20 import facet


def source():
    initial = base()
    for f in (Path(__file__), *Path(facet.__file__).parent.glob("*.py")):
        initial[f.relative_to(locked.ROOT).as_posix()] = io.digest(f)
    return initial


def run(name, seal, output):
    out = io.root(output)
    io.require(
        not out.exists()
        and all(k not in sys.modules for k in ("recipe", "material_grade", "radiance", "stage")),
        "prediction_only",
    )
    tags = []
    rows = []
    guard = source()
    for i, f, c, t in frames(name, seal):
        io.require(i == len(tags) and t not in tags, "bad_slot")
        if i == 0:
            cam = c
        io.require(c == cam, "different_device")
        tags.append(t)
        start = perf_counter()
        answer = facet.evaluate(f, c)
        rows.append(dict(ms=1000.0 * (perf_counter() - start), **answer))
    io.require(len(rows) == 12 and source() == guard, "unfinished")
    out.mkdir()
    path = out / "predictions.json"
    locked.write(
        path,
        io.text(
            locked.hd._plain(dict(suite=name, seal=seal, code=guard, slots=tags, cam=cam, rows=rows))
        ),
    )
    print("MEASUREMENT", output, io.digest(path))


if __name__ == "__main__":
    p = ArgumentParser()
    for k in ("name", "seal", "output"):
        p.add_argument(k)
    run(**vars(p.parse_args()))
