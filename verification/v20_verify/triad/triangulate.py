"""E97 direct cycles, fixed methods then a single current-pixel challenge."""

from collections import Counter
from pathlib import Path
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "registration" / "leverage"))
import predict_directions as info
from observations import samples, native, ungraded, tr, measure
from predict import d, sha, duel_mv
from geometry_v11.v20 import triad

PREVIOUS = ("first01", "32edc8ec8cd0386f795af6096f7471ecf3adb0039b61836c448b430a5dae808f")
ARMS = ("refine", *triad.METHODS)


def version():
    files = (Path(__file__), Path(triad.__file__))
    return dict(info.version(), **{p.relative_to(d.ROOT).as_posix(): sha(p) for p in files})


def run():
    frozen = version()
    d.require(ungraded() and "triangulate_grade" not in sys.modules and native.connect(), "graded")
    models, graph, camera = info.previous(*PREVIOUS)
    rows = {}
    t = perf_counter()
    for uid, frames, cam in samples():
        d.require(uid not in rows and uid in models and cam == camera, "wrong_input")
        initial, current, base = tr.anchors(frames, dict(cam))
        d.require(base == models[uid], "anchor_changed")
        pairs = triad.triangles(uid, graph)
        row = dict(refine=base, reasons={}, cycles=len(pairs), shift_px={})
        tested = {}
        if pairs:
            d.require(current is not None, "missing_view")
            ev = native.Evidence(frames)
        for arm in ARMS[1:]:
            try:
                model, shift = triad.propose(uid, graph, models, cam, arm)
                candidate = tr.shape(model, cam)
                key = tuple(candidate["dims"])
                if key not in tested:
                    verified = duel_mv.validate(
                        frames, current.chart, base, candidate, ev, current.proposal["method"]
                    )
                    tested[key] = verified
                d.require(tested[key] == candidate, "unverified_pose")
                row[arm] = candidate
                row["reasons"][arm] = "used"
                row["shift_px"][arm] = float(shift)
            except measure.NUMERIC as exc:
                row[arm] = base
                row["reasons"][arm] = str(exc)[:80]
        rows[uid] = row
        if pairs:
            del ev
        del initial, current, frames
    d.require(frozen == version() and ungraded() and set(rows) == set(models), "changed")
    print(
        "cycle views",
        sum(r["cycles"] > 0 for r in rows.values()),
        "elapsed",
        round(perf_counter() - t, 1),
    )
    for method in ARMS[1:]:
        print(method, Counter(r["reasons"][method] for r in rows.values()))
    d.save(
        "v20_cycles",
        dict(
            scope="e97_dev",
            sources=frozen,
            rows=rows,
            prior=PREVIOUS,
            checked=216,
            arms=ARMS,
            operator_confirmed=False,
            blind=False,
            board=False,
            publishable=False,
        ),
    )


if __name__ == "__main__":
    run()
