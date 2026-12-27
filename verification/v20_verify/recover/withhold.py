"""Hide one complete pose, then try to reacquire it from its eight RTL frames.
This measures a counterfactual, not additional success on the original corpus.
"""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter

from angles import (
    LOCKS,
    code,
    sealed,
    get_frames,
    rot,
    compare,
    require,
    recover,
    measure,
    result,
    digest,
    hd,
)


def version():
    return dict(code(), **{Path(__file__).name: digest(Path(__file__))})


def trial(old, cam, frames):
    trace = {}
    try:
        box = recover.recover(frames, cam, old, confirmed=True, fixed=True, trace=trace)
        return box, dict(trace, reason="ok")
    except measure.NUMERIC as exc:
        return None, dict(trace, reason=str(exc)[:96])


def run(label):
    root = compare.folder_name(label)
    require(not root.exists(), "output_exists")
    rot.cv2.setNumThreads(1)
    files = version()
    base = sealed("native", LOCKS["native"])
    pixels = base["pixels"]
    cases = []
    for start in range(0, 12, 3):
        group = pixels[start : start + 3]
        for j in range(3):
            # Only two independent primary observations, never the hidden model.
            old = [r["branches"]["resection"] for n, r in enumerate(group) if n != j]
            cam = group[j]["cam"]
            frames = get_frames("native", start + j, cam, group[j]["token"])
            t = perf_counter()
            b, receipt = trial(old, cam, frames)
            elapsed = perf_counter() - t
            require(rot.fingerprint(frames) == group[j]["token"], "mutation")
            del frames
            matrix = [
                r["final"] if n != j else ({"held": b} if b else {}) for n, r in enumerate(group)
            ]
            joint = result(matrix, cam, True)
            if not joint["compatible"]:
                b = None
            cases.append(
                dict(proposal=b, joint=joint, ordinal=start + j, trace=receipt, elapsed_s=elapsed)
            )
            print(
                "test",
                start + j,
                receipt["reason"],
                joint.get("reason", "ok"),
                round(elapsed, 2),
                flush=True,
            )

    bad = {}
    for query in (12, 0, 3, 6):
        cam = pixels[query]["cam"]
        inp = get_frames("native", query, cam, pixels[query]["token"])
        for start in [0, 3, 6]:
            require(pixels[start]["cam"] == cam, "mixed_lenses")
            old = [r["branches"]["resection"] for r in pixels[start : start + 2]]
            b, info = trial(old, cam, inp)
            key = (
                "empty" if query == 12 else "repeat" if start == query else "other_position"
            ) + f"_{query}_{start}"
            bad[key] = info["reason"]
        del inp
    frames = list(get_frames("native", 2, cam, pixels[2]["token"]))
    old = [r["branches"]["resection"] for r in pixels[:2]]
    for end in ("missing_endpoint", "missing_depth"):
        ids = (-1,) if end == "missing_endpoint" else range(8)
        for i in ids:
            z = frames[i].copy()
            z["disp_q"] = 0
            z["conf"] = 0
            z.flags.writeable = False
            frames[i] = z
        bad[end] = trial(old, cam, frames)[1]["reason"]
    require(files == version(), "changed_source")
    root.mkdir()
    print("controls", bad, flush=True)
    print(
        "WITHHELD",
        label,
        rot.write(
            root / "reserved_view.json",
            hd._plain(
                dict(
                    source=LOCKS["native"],
                    version=files,
                    synthetic=True,
                    physical=False,
                    blind=False,
                    records=cases,
                    controls=bad,
                )
            ),
        ),
        flush=True,
    )


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("label")
    run(p.parse_args().label)
