"""One E97 development roll per method. No labels in the fitting process.

The candidate receives 8 immutable exposures, calibration, the fixed map and
possibly two automatically generated anchors. No per-group names or sizes.
"""
from argparse import ArgumentParser
from collections import Counter
from dataclasses import replace
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
import re
import sys
from time import perf_counter

import dev_roll as d
import precision_benchmark as control
import studio_archive as archive
from geometry_v11 import grid_cache, measure
from geometry_v11.optics import native
from geometry_v11.quality.scoped_motion import Rays
from geometry_v11.v19 import acquire

METHODS = ("refine", "solo", "cascade")


def module_name(name):
    d.require(re.fullmatch("[a-z][a-z0-9]{0,19}", name), "bad route")
    return "duel_" + name


def identity(route):
    root = Path(__file__).parent.resolve()
    stem = module_name(route)
    plugin = [root / (stem + ".py"), *root.glob(stem + "_*.py")]
    d.require(all(p.is_file() and p.resolve() == p for p in plugin), "missing source")
    common = [Path(__file__).resolve(), grid_cache.MODULE, grid_cache.STAMP,
              Path(archive.decode.__code__.co_filename).resolve(), Path(control.__file__).resolve(),
              d.ROOT/"software/host_pc/udp_contest_v9.py", native.SO, native.TAG]
    if control.cold_kernel.library() is not None:
        common.extend(control.cold_kernel.paths())
    return d.version(*common, *plugin)


def setup():
    proof = archive.local(archive.RESULTS / archive.STATION / "summary.json")
    d.require(archive.sha(proof) == archive.PROOF, "missing development calibration")
    binding, geom, grid = archive.decode(archive.get(proof)["binding"]["wired"])
    wire, cam, _, _ = archive.station()
    d.require(geom.wire.epoch == wire.epoch == binding["epoch"] == 97 and
              geom.wire.calib_id == wire.calib_id and measure.camera(geom) == cam and
              binding["grid"] == sha256(grid).hexdigest(), "mismatched calibration")
    plan, rays = grid_cache.Plan(grid), Rays(grid)
    d.require(not rays.words.flags.writeable and plan.digest == rays.signature == binding["grid"]
              and d.np.array_equal(plan.plan, rays.words.ravel()), "map identity")
    return plan, rays.words, cam


def shape(p, cam):
    if "reason" in p:
        d.require("dims" not in p and isinstance(p["reason"], str) and 0 < len(p["reason"]) <= 100,
                  "ambiguous refusal")
        return {"reason": p["reason"]}
    d.require(p["accuracy_verified"] is False, "unjustified certification")
    g = measure.geometry(p["dims"], p["corners"], cam, p["xyz"])
    d.require(all(d.np.allclose(g[k], p[k]) for k in g), "inconsistent geometry")
    return g


def clean(info):
    # Scalar metadata and small diagnostics only. Disallow pixel arrays or frames.
    def convert(x):
        if isinstance(x, d.np.generic):
            return x.item()
        if isinstance(x, dict):
            return {str(k):convert(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)) and len(x) <= 32:
            return [convert(v) for v in x]
        if isinstance(x, str):
            d.require(len(x) <= 180, "overly long metadata")
            return x
        d.require(x is None or isinstance(x, (float, bool, int)), "metadata must be scalar")
        return x
    converted = convert(info)
    d.require(len(json.dumps(converted, allow_nan=False)) < 8192, "oversized metadata")
    return converted


def anchors(frames, cam):
    initial, baseline = None, None
    try:
        initial = acquire.cold(frames, dict(cam), trace={}, uprights=False)
        baseline = acquire.reviewed(replace(initial, trace=dict(initial.trace)), frames, "refine")
    except measure.NUMERIC as exc:
        return initial, baseline, {"reason": str(exc)[:90] or "refused"}
    return initial, baseline, shape(baseline.proposal, cam)


def estimate(frames, cam, maps, solve):
    start = perf_counter()
    initial, baseline, old = anchors(frames, cam)
    split = perf_counter()
    model, info = solve(frames, dict(cam), maps, initial, baseline)
    extra = 1000. * (perf_counter() - split)
    if baseline is not None:
        d.require(shape(baseline.proposal, cam) == old, "baseline mutation")
    candidate = shape(model, cam)
    return dict(refine=old, solo=candidate, cascade=candidate if "dims" in candidate else old,
                trial=dict(base_ms=1000. * (split-start), extra_ms=extra, info=clean(info)))


def ungraded():
    return "grade" not in sys.modules and "joint_score" not in sys.modules


def run(route):
    solve = import_module(module_name(route)).solve
    d.require(ungraded() and native.connect(), "verified native geometry required")
    source = identity(route)
    plan, maps, expected = setup()
    rows = {}
    for key, frames, cam in control.samples():
        d.require(key not in rows and cam == expected and len(frames) == 8, "wrong session")
        d.require(not maps.flags.writeable and d.np.array_equal(plan.plan, maps.ravel()) and
                  all(plan.check(t.tobytes()) == 0 for t in frames), "map mismatch")
        rows[key] = estimate(frames, cam, maps, solve)
    d.require(len(rows) == 27 and ungraded() and source == identity(route), "unsealed predictions")
    print("route", route, Counter(r["solo"].get("reason", "returned") for r in rows.values()),
          "extra_ms p50/90/95/max", d.summary([r["trial"]["extra_ms"] for r in rows.values()]))
    d.save("duel_" + route + "_pred", dict(type="duel_e97_v1", route=route, source=source,
           methods=list(METHODS), grid_digest=plan.digest, camera=expected, rows=rows,
           development_only=True, board=False, blind=False, accuracy_verified=False))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("route")
    run(p.parse_args().route)
