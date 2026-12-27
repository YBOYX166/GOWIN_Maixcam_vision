"""Synthetic development rotation sets, independent of room and parcel data.

Each sample is generated in optical space. The solver is never told a
heading, turn direction, box size, print, subject mask or measured distance.
Serialize only numeric observations. Score them in a different process.
"""
import argparse
import itertools
import json
from pathlib import Path
from time import perf_counter

import compare
import drive as d
from drive import sim, optical, cv2, np, digest, require, write, fingerprint
from geometry_v11 import measure
from geometry_v11.v20 import continuous, hd_evidence, multiview, pivot


def plan(batch):
    require(batch in ("study", "transfer"), "unknown_matrix")
    base = 1832700 if batch == "study" else 2832700
    for i, (dist, form, surface) in enumerate(
            itertools.product((500, 1000, 2000, 3000),
                              ("regular", "thin", "large"), ("print", "weak"))):
        if dist < 2000 and form == "large":
            continue
        # Same focal length for the whole turn. Keep exceptions to field
        # of view and D96 in the denominator.
        mode = "hd_wide" if dist == 500 else "hd_crop"
        if batch == "transfer":
            mode = "hd_wide"
        sign = (-1.) ** ((i//2+i) % 2)
        angles = (16., 39., 64.) if batch == "study" else (19., 43., 70.)
        art = base + i if surface == "print" else None
        samples = [sim.Scene(dist, sign*yaw, surface, form, base+201+4*i+j)
                   for j, yaw in enumerate(angles)]
        yield samples, mode, art
    for i, dist in enumerate((500, 3000)):
        mode = "hd_wide" if dist == 500 or batch == "transfer" else "hd_crop"
        yield [sim.Scene(dist, 0., "empty", "empty", base+555+3*i+j)
               for j in range(3)], mode, None


def series(batch):
    for items, mode, art in plan(batch):
        cam = sim.camera(mode)
        for item in items:
            yield optical.prepare(item, cam, art, False), cam


def sources(*extra):
    files = [Path(__file__), Path(pivot.__file__), Path(multiview.__file__), *extra]
    return {**compare.code(), **{f.relative_to(d.core.ROOT).as_posix():digest(f) for f in files}}


def observe(frames, cam):
    start = perf_counter()
    model, log = continuous.reconstruct(frames, cam)
    note = dict(model=model, primary=log.get("primary_reason", log["reason"]),
                reason=log["reason"], top=log["top"], facets=log["facets"],
                floor=log["floor"], source=log["source"], ms=log["elapsed_ms"])
    if model:
        try:
            ev = hd_evidence.evidence(frames, {})
            require(isinstance(log["floor"], dict), "no_floor")
            note["factors"] = pivot.observe(model, cam, log["floor"], ev).portable()
        except measure.NUMERIC as exc:
            note["factor_error"] = str(exc)[:96]
    note["total_ms"] = 1000.*(perf_counter()-start)
    return note


def predict(label, batch, generator=series, method=observe, extra=(), base=None):
    cv2.setNumThreads(1)
    folder = compare.folder_name(label)
    folder.mkdir(parents=True)
    frozen = sources(*extra)
    rows = []
    with (folder/"events.jsonl").open("x", encoding="ascii") as out:
        for frames, cam in generator(batch):
            h = fingerprint(frames)
            if base is None:
                note = method(frames, cam)
            else:
                original = base["rows"][len(rows)]
                require(original["pixel_sha256"] == h and original["cam"] == cam, "pair_mismatch")
                note = method(frames, cam, original)
            require(h == fingerprint(frames), "modified_frame")
            note.update(pixel_sha256=h, cam=cam)
            rows.append(note)
            print(json.dumps(note, sort_keys=True, allow_nan=False), file=out, flush=True)
            if len(rows)%3 == 0:
                print(len(rows)//3, [row["reason"] for row in rows[-3:]], flush=True)
            del frames
    require(frozen == sources(*extra) and len({r["pixel_sha256"] for r in rows}) == len(rows)
            and len(rows) == len(list(plan(batch)))*3, "input_change")
    seal = write(folder/"predictions.json", dict(sources=frozen, physical=False, blind=False,
                                                batch=batch, rows=rows))
    print("PREDICT", label, seal)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("label")
    ap.add_argument("batch", choices=["study","transfer"])
    a = ap.parse_args()
    predict(a.label, a.batch)
