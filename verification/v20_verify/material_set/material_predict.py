"""Run the fixed print estimator on anonymous development blocks.

Input contains only decoded OSH4 permits, rectified optics and camera data.
An intentionally incorrect same-item assertion is among the challenges.
"""

from argparse import ArgumentParser
from pathlib import Path
import sys
import material_reader as reader
from material_reader import io

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "faceprint"))
import print_predict as locked


def sources():
    inputs = locked.version()
    p = Path(__file__).resolve()
    inputs[p.relative_to(locked.ROOT).as_posix()] = io.digest(p)
    return inputs


def frames(name, seal):
    for i, group, cam, tag in reader.load(name, seal):
        # Preserve read-only mmap backing but strip subclass methods.
        q = tuple(io.np.asarray(f) for f in group)
        io.require(
            all(
                not e.flags.writeable and io.np.shares_memory(e, f)
                for e, f in zip(q, group, strict=True)
            ),
            "read_only",
        )
        yield i, q, cam, tag


def predict(name, seal, output):
    inbox = io.root(name)
    dest = io.root(output)
    io.require(not dest.exists(), "new_receipt_required")
    before = sources()
    io.require(
        all(m not in sys.modules for m in ("recipe", "radiance", "material_grade", "stage")),
        "no_labels",
    )
    res = locked.execute(frames(name, seal))
    io.require(len(res["slots"]) == 12 and before == sources(), "wrong_amount")
    io.require(io.digest(inbox / "receipts.json") == seal, "transcript_mismatch")
    payload = dict(
        suite=name, source=seal, versions=before, physical=False, synthetic=True, blind=False, **res
    )
    dest.mkdir()
    file = dest / "triad.json"
    locked.write(file, io.text(locked.hd._plain(payload)))
    print("MEASUREMENT", output, io.digest(file), flush=True)


if __name__ == "__main__":
    p = ArgumentParser()
    for key in ("name", "seal", "output"):
        p.add_argument(key)
    predict(**vars(p.parse_args()))
