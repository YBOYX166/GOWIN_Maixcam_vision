"""Controlled three-turn alternatives. Same immutable pixels as the baseline.

Run the first independent estimator once. Where available, a previous
successful pose is an additional, *causal* seed only. Never feed a later
view backwards or supply angle labels to acquire a failed pose.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import rotation as rot
from rotation import compare, digest, require, measure, np, pivot, hd_evidence
from geometry_v11.v20 import envelope, rotor, hd


def sources():
    return [Path(__file__),Path(envelope.__file__),Path(rotor.__file__)]


def test(method, frames, cam, ev, chart, initial, floor):
    started = perf_counter()
    log = {}
    result = dict(model=None)
    try:
        if method=="extent":
            fit = envelope.find(chart,ev,frames,log)
            model = envelope.reviewed(chart,ev,frames,fit,log)
        else:
            require(initial is not None,"no_previous_pose")
            model = rotor.oriented(frames,cam,initial,chart,ev,log)
        result.update(reason="ok",model=model)
        try:
            result["factors"] = pivot.observe(model,cam,floor,ev).portable()
        except measure.NUMERIC as e:
            result["factor_error"] = str(e)[:72]
    except measure.NUMERIC as exc:
        result["reason"] = str(exc)[:96]
    result["ms"] = 1000.*(perf_counter()-started)
    result["audit"] = hd._plain(log)
    return result


def observe(frames,cam,old,prior):
    trace = {}
    result = dict(model=old["model"],reason=old["reason"])
    try:
        trace["motion"] = hd_evidence.validate(frames)
        ev = hd_evidence.evidence(frames,trace)
        chart,floor = hd_evidence.floor(ev,cam)
        result["extent"] = test("extent",frames,cam,ev,chart,None,floor)
        result["turn"] = test("turn",frames,cam,ev,chart,prior,floor)
    except measure.NUMERIC as exc:
        for name in ("extent","turn"):
            result[name] = dict(model=None, reason=str(exc)[:96])
    return result


class Series:
    def __init__(self, seal):
        self.count = 0
        self.prior = None
        self.seal = seal

    def __call__(self, frames, cam, old):
        if self.count%3==0:
            self.prior = None
        obs = observe(frames,cam,old,self.prior)
        # Only the first complete primary anchor may initialise the turn arm.
        # A guided fit may not propagate its estimates into further poses.
        if self.prior is None and old["model"] is not None:
            self.prior = old["model"]
        self.count += 1
        obs["source_seal"] = self.seal
        return obs


def read(label,seal,extra=()):
    path = compare.folder_name(label)/"predictions.json"
    require(digest(path)==seal, "prediction_change")
    data = json.loads(path.read_bytes())
    require(data["sources"]==rot.sources(*extra) and not data["blind"] and not data["physical"],
            "scope_changed")
    return data


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("base")
    ap.add_argument("seal")
    a = ap.parse_args()
    base = read(a.base,a.seal)
    rot.predict(a.name,base["batch"],method=Series(a.seal),extra=sources(),base=base)
