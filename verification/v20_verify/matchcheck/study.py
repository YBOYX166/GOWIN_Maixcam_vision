"""Independent no-label diagnostic, complete anonymous quartet and live-only vetoes."""
from collections import Counter
from pathlib import Path
from time import perf_counter
from hashlib import sha256
import os
import sys

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "shift_set"))
import shift_reader
from shift_reader import np, wire, require
from geometry_v11 import measure
from geometry_v11.v20 import extent, hd_probe as hd, matchcheck, upright
import cv2

cv2.setNumThreads(1)
SOURCE = "shift_walk"
SEAL = "73ab71443440643fe181b8a982e03205b951cb5247ac7fce28cd087685a10025"


def code():
    return {p.name: sha256(p.read_bytes()).hexdigest()
            for p in (Path(matchcheck.__file__), Path(__file__))}


def projections(first, cam):
    """Unverified geometry only for later stratification, never inside matching."""
    cam = hd.camera(cam, require_hd=True)
    extent.hd_evidence.validate(first)
    p = extent.Occupancy(extent.Scene(first, cam))
    model = dict(hd.geometry(dict(corners=p.start().points()), cam), method="walls")
    point = hd.prepare_q6(cam, model)
    full, size = upright.window.support(model, cam)
    print("full-width", [size.get(k, 0) for k in range(3)])
    return model, point, full


def veto(model, cam, fields):
    # Preserve the original production decision even when the hypothetical
    # intersection contains only geometrically consistent rays.
    try:
        return upright.window.verify(model, cam, [None]*8 + fields)
    except measure.NUMERIC as ex:
        return {"refused": str(ex)[:96]}


def report(scope, frozen, fields, counts, by_face, causes):
    rows = {}
    pivots = {}
    for field in fields:
        q = field["disp_q"]
        conf = field["conf"]
        masks = frozen.observe(q, conf)
        for k, mask in masks.items():
            if counts is not None:
                counts[k] += int(mask.sum())
            summary = scope(q, mask)
            pivots.setdefault(k, Counter())[summary["reason"]] += 1
            for face, item in zip(scope.faces, summary["faces"], strict=True):
                rows.setdefault((face.axis, k), []).append(item)
                if by_face is not None:
                    key = "wall" if face.axis else "roof"
                    by_face[key, k, "rays"] += item["valid"]
                    by_face[key, k, "ok"] += item["inliers"]
                    by_face[key, k, "supported"] += int(item["ok"])
                    by_face[key, k, "conflict"] += int(item["conflict"])
                    if k == "old":
                        pick = (face.y, face.x)
                        ans = q[pick]
                        valid = mask[pick] & (ans > 64.*scope.delta) & (
                            face.x - ans/64. >= 5.)
                        flags = frozen.flags[pick][valid]
                        for why, bit in matchcheck.NAMES.items():
                            causes[key, why] += int(np.count_nonzero(flags & bit))
                        causes[key, "changed"] += int(np.count_nonzero(
                            abs(ans[valid].astype(np.int32) - frozen.reference[pick][valid])
                            > matchcheck.TAU))
    if not rows:
        print("no supported footprint")
        return
    print("verdicts", {k: dict(v) for k, v in pivots.items()})
    for axis in sorted({k[0] for k in rows}):
        print("axis", axis, "rays:inliers/median px for 3 frames")
        for k in pivots:
            values = rows[axis, k]
            med = [round(row["median_px"], 3) if row["median_px"] is not None else None
                   for row in values]
            print(k, sum(row["valid"] for row in values), sum(row["inliers"] for row in values),
                  med, [row["cells"] for row in values])


def run():
    require(not any(key in sys.modules for key in ("shift_motion", "shift_grade", "shift_stage",
                                                   "recipe", "radiance", "material_grade")),
            "diagnostic_only")
    versions = code()
    print("frozen before any projection", versions)
    tags = set()
    totals, stats, causes = Counter(), Counter(), Counter()
    for index, frames, cam, tag in shift_reader.load(SOURCE, SEAL):
        require(index == len(tags) and tag not in tags and len(frames) == 11, "wrong_receipt")
        tags.add(tag)
        t0 = perf_counter()
        frozen = matchcheck.freeze(frames[:8])
        stamp = frozen.fingerprint()
        print("anonymous slot", index, "freeze ms", round((perf_counter()-t0)*1000, 2),
              "map", stamp, flush=True)
        try:
            model, ordinary, wide = projections(frames[:8], cam)
        except measure.NUMERIC as ex:
            print("unavailable", str(ex)[:96])
            ordinary = hd.Probe(matchcheck.HD, cam["d_cx"], (), "walls")
            model = None
        # No held-out image or hidden confidence field enters the diagnostic.
        fields = [dict(disp_q=f["disp_q"], conf=f["conf"] & wire.CONF_LIVE) for f in frames[8:]]
        if model is not None:
            print("unchanged veto", veto(model, cam, fields))
        report(ordinary, frozen, fields, totals, stats, causes)
        if model is not None:
            print("full footprint only")
            report(wide, frozen, fields, None, None, None)
        require(frozen.fingerprint() == stamp, "map_changed")
        del frames, fields, frozen, ordinary
    require(len(tags) == 4 and versions == code(), "changed_input")
    print("all", dict(totals))
    for name in ("roof", "wall"):
        print(name, "old rays, non-exclusive causes", {k: n for (a,k),n in causes.items()
                                                       if a == name})
        for k in totals:
            print(k, [stats[name,k,m] for m in ("rays", "ok", "supported", "conflict")])


if __name__ == "__main__":
    run()
