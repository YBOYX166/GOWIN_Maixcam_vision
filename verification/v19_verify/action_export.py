"""Check actual report serialization and repeat API on the frozen E97 deck.

No fake E99 timestamps or sends. The user path after frame validation is
called with immutable E97 development pixels and a verified calibration.
"""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
import json

import dev_roll as d
import duel_run as duel
from geometry_v11 import dashboard
from geometry_v11.studio import high_exposure
from geometry_v11.quality import replicate


def check(name):
    frozen = d.read(name)
    d.require(frozen["type"]=="duel_e97_v1" and frozen["route"]=="action"
              and frozen["development_only"] is True and
              frozen["board"] is frozen["blind"] is frozen["accuracy_verified"] is False,
              "not an action reference")
    digest = sha256(d.path(name).read_bytes()).hexdigest()
    source = duel.identity("action")
    plan,_,camera = duel.setup()
    d.require(camera==frozen["camera"] and plan.digest==frozen["grid_digest"],"calibration")
    station = SimpleNamespace(auto=SimpleNamespace(refinement="refine",temporal_guard=True))
    decisions = Counter()
    count = 0
    for key,frames,cam in duel.control.samples():
        d.require(cam==camera and all(plan.check(f.tobytes())==0 for f in frames), "wrong map")
        box,detail = high_exposure.estimate(station,frames,cam,[])
        payload = json.loads(dashboard.encode(dict(box=box,evidence=detail)))
        expected = frozen["rows"][key]
        candidate = payload["box"] if box else dict(reason=detail["combined"])
        d.require(payload["evidence"]["solver"]=="v19_refine" and
                  duel.shape(candidate,cam)==expected["solo"]==expected["refine"],"changed outcome")
        if box:
            replicate.Measurement.read(payload["box"],cam)
        decisions[detail.get("solution",detail["combined"])] += 1
        count += 1
    d.require(count==27 and source==duel.identity("action") and duel.ungraded(), "unsealed test")
    print("Matched",count,"reports",decisions)
    d.save("action_export",dict(type="development_export",name=name,prediction=digest,
           source=source,runner=sha256(Path(__file__).read_bytes()).hexdigest(),counts=decisions,
           board=False,blind=False,development_only=True,accuracy_verified=False))


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("name")
    check(**vars(p.parse_args()))
