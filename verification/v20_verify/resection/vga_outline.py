"""Replay real E97 whitelisted pixels using one image-selected empty view.
All 27 bursts, including empty controls, are evaluated. Only a preapproved
label-free list of the six empty tokens is needed. No self comparisons.
"""

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "optical_core"))
from vga_predict import d, sha, baseline, require, measure, sources as controls
import precision_benchmark as serial

sys.path.insert(0, str(HERE.parent / "intake"))
import osc9_geometry as shots
import osc9_outline
from geometry_v11 import field_reference
from geometry_v11.studio import inspection

LIST = "refcheck_selection_20261226_213040_070072.json"
SEAL = "cf23ebf44165cf185e3fe48dc2c12b0745321ee46249763d81d7c9d22cd4be1a"


def sources():
    files = [
        Path(__file__),
        Path(serial.__file__),
        Path(shots.__file__),
        Path(osc9_outline.__file__),
        Path(inspection.__file__),
    ]
    return {**controls(), **{f.relative_to(d.ROOT).as_posix(): sha(f) for f in files}}


def empty_ids():
    require(sha(d.path(LIST)) == SEAL, "unidentified_inputs")
    data = d.read(LIST)
    keys = {k for k, s in data["selection"].items() if s == "empty"}
    require(
        data["type"] == "refcheck_selection"
        and not data["labels"]
        and not data["images"]
        and len(keys) == 6,
        "no_reference",
    )
    return keys


def bank(camera):
    tokens = empty_ids()
    choices = {}
    for key, frames, c in serial.samples():
        require(c == camera, "wrong camera")
        if key in tokens:
            choices[key] = shots.OutlineReference(frames, c)
    require(set(choices) == tokens, "changed_references")
    return choices


def pick(raw, cam, options):
    chart, info = shots.floor.estimate(raw, cam)
    eyes = shots.field_rim.data8(raw)[:2]
    features = tuple(field_reference.features(im) for im in eyes)
    independent = shots.fingerprints(raw)
    choices = []
    for slot in options:
        if slot.blank is None or not slot.keys.isdisjoint(independent):
            continue
        try:
            match = shots.background.align(slot.blank, eyes, features, chart, info)
            if match.proof["max_shift_px"] <= shots.repeat_projection.MAX_MOVE_PX:
                choices.append((max(s["p90_px"] for s in match.proof["eyes"]), slot))
        except measure.NUMERIC:
            continue
    require(choices, "no_compatible_setup")
    return min(choices, key=lambda item: item[0])


def run():
    frozen = sources()
    anchors, camera = baseline.control()
    refs = bank(camera)
    rows = {}
    for key, raw, cam in serial.samples():
        require(key in anchors and cam == camera, "unexpected camera")
        options = [v for k, v in refs.items() if k != key]
        old = anchors[key]
        try:
            residual, candidate = pick(raw, cam, options)
            other, note = candidate.inspect(raw)
            log = dict(
                p90_px=residual, reason=note["reason"], stage=note["stage"], route=note["route"]
            )
        except measure.NUMERIC as exc:
            log = dict(reason=str(exc)[:80], stage="selection")
            other = None
        rows[key] = dict(
            primary=old,
            outline=other or dict(reason=log["reason"]),
            outline_first=other or old,
            fill_only=other if other and "dims" not in old else old,
            registration=log,
        )
    require(len(rows) == 27 and sources() == frozen, "unknown_inputs")
    d.save(
        "v20_outline",
        dict(
            scope="e97_dev",
            sources=frozen,
            base=baseline.SOURCE,
            rows=rows,
            references=SEAL,
            ref_status=[r.reason for r in refs.values()],
            blind=False,
            board=False,
            accuracy_verified=False,
        ),
    )


if __name__ == "__main__":
    run()
