"""Predict every unordered triple first. Object identity is a scoring-only join."""
from argparse import ArgumentParser
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import sys

import dev_roll as d
from dev_roll import np, require
from geometry_v11.optics.projective import Pose
from geometry_v11.quality.replicate import Measurement, compare
from repeat_geometry import weighted, information

METHODS = ("median", "average", "weighted", "information")


def code():
    return {p.name:sha256(p.read_bytes()).hexdigest() for p in
            [Path(__file__),Path(__file__).with_name("repeat_geometry.py"),
             Path(sys.modules[Pose.__module__].__file__),Path(sys.modules[compare.__module__].__file__)]}


def readout(shape, cam):
    # Don't invent a live solver method, clock, operator confirmation or Visit.
    if "dims" not in shape:
        return None
    pose = Pose.read(shape["corners"],cam)
    order = [1,2,0] if pose.side[1] >= pose.side[2] else [2,1,0]
    xyz = pose.center-np.array([cam["baseline_mm"]*.5,0.,0.])
    depth = float(np.linalg.norm(xyz))
    facing = abs(pose.axes[order]@xyz/depth)
    require(np.allclose(pose.side[order],shape["dims"]) and
            np.isclose(depth, shape["rig_range_mm"]) and shape["accuracy_verified"] is False,
            "inconsistent model")
    return Measurement(tuple(shape["dims"]), tuple(facing.tolist()), depth)


def predict(items, camera):
    if any(m is None for m in items):
        return dict(reason="no_model")
    gate = compare(items)
    if not gate["ok"]:
        return dict(reason=gate["reason"])
    spans = np.array([m.spans for m in items])
    rows = dict(median=gate["median_mm"], average=spans.mean(0), weighted=weighted(items))
    try:
        fit = information(items, camera["baseline_mm"])
        if np.all(fit>=spans.min(0)) and np.all(fit<=spans.max(0)):
            rows["information"] = fit
    except ValueError:
        pass
    for dims in rows.values():
        require(np.min(dims) > 0. and np.isfinite(dims).all(), "bad combination")
    return dict(rows=rows)


def run(button,action):
    before = code()
    samples, seals = {}, {}
    for route,name in (("button",button),("action",action)):
        result = d.read(name)
        require(result["type"]=="duel_e97_v1" and result["route"]==route and
                result["blind"] is result["board"] is result["accuracy_verified"] is False and
                result["development_only"] is True and len(result["rows"])==27, "untrusted input")
        if route=="button":
            cam, grid = result["camera"], result["grid_digest"]
            ref = {k:r["refine"] for k,r in result["rows"].items()}
        require(cam==result["camera"] and grid==result["grid_digest"] and
                ref=={k:r["refine"] for k,r in result["rows"].items()}, "mixed control")
        seals[route] = dict(name=name,digest=sha256(d.path(name).read_bytes()).hexdigest())
        samples[route] = {k:readout(r["solo"],cam) for k,r in result["rows"].items()}
    outputs = []
    for keys in combinations(sorted(ref),3):
        outputs.append(dict(ids=keys, **{m:predict([x[k] for k in keys],cam) for m,x in samples.items()}))
    require(len(outputs)==2925 and "grade" not in sys.modules and "joint_score" not in sys.modules
            and before==code(), "prediction scope")
    d.save("repeat_pred",dict(type="triple_diagnostic",methods=list(METHODS),rows=outputs,inputs=seals,
           source=before,operator_confirmed=False,accuracy_verified=False,live=False,blind=False,
           development_only=True))


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("button")
    p.add_argument("action")
    run(**vars(p.parse_args()))
