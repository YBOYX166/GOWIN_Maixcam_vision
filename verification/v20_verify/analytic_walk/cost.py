"""Attribute compute costs for a previously observed software-only plan.

Replay the recorded request indices, not a fresh timing measurement. Never
pass the size, angle or trajectory to geometry. Fail if the sensor payload
or any of the three fitted proposals changed. No images are saved.
"""
import argparse
import cProfile
from hashlib import sha256
from pathlib import Path
from pstats import Stats
from time import perf_counter

from walk import room, require, LAG
from motion_rig import np, Projector, sequence, wire
from geometry_v11.v20 import edge_fit, constrained, review_once
from geometry_v11.v20.still_fast import inspect
from geometry_v11.v20.trackproof import contract

PLAN = "0b8b2f9d1bd72f7318cf0a0454613c1bd9c2f638f463ee3ed505c5242392546d"
HISTORY = "3126178241b6a943b603d5f38bb287fb7c986bc1d18020cf57a4a855e4e852f0"
STOPS = (27+LAG,147+LAG,271+LAG)


def stops():
    a = Projector(811)
    slot, block, checks = 0, [], []
    key = sha256()
    for i, place in enumerate(sequence(a.left.angles,"turn",overlap=True,hold=True),1):
        j = i - STOPS[slot]
        if i % 24 == 0:
            room()
        live, full = a.capture(i, place, 0<=j<8)
        if j < 0:
            continue
        if full is not None:
            contract.validate_planes(full)
            require(contract.live_crc(full)==live.crc, "join")
            key.update(full.crc.to_bytes(4,"big"))
            block.append(full.pixels)
        else:
            contract.validate_planes(live)
            checks.append((live.q,live.conf))
        if j == 10:
            require(len(block)==8 and len(checks)==3,"cut")
            yield tuple(block),checks,a.cam
            slot += 1
            block,checks = [],[]
            if slot == 3:
                break
    require(slot==3 and key.hexdigest()==HISTORY,"different_input")


def timed(task, enabled):
    profile = cProfile.Profile() if enabled else None
    t = perf_counter()
    if enabled:
        profile.enable()
    result = task()
    if enabled:
        profile.disable()
    print(round(1000.*(perf_counter()-t),1),"ms",room(),"MiB")
    if enabled:
        log = Stats(profile)
        # Caller totals overlap. Use the first column for exclusive seconds.
        items = [(d[2],d[3],d[1],Path(f).name,ln,n)
                 for (f,ln,n), d in log.stats.items() if "/geometry_v11/" in f.replace(chr(92),"/")]
        for direct,total,n,f,l,k in sorted(items,key=lambda row:-row[1])[:14]:
            print(f"{direct:.3f} {total:.3f} {n:4} {f}:{l} {k}")
    return result


def score(result):
    require(result["detail"]["frozen"]==PLAN and result["accepted"] and
            not result["metric_authorized"], "not_reference")
    # Unseal only the analytic source parameters from the fixed pinhole fixture.
    from motion_rig import Rig
    rig = Rig(811)
    xyz = rig.origin-[rig.cam["baseline_mm"]*.5,0.,0.]
    truth = np.r_[rig.sides[[1,2,0]],np.prod(rig.sides)*.001,np.linalg.norm(xyz)]
    for key,models in (("independent",[q["model"] for q in result["seeds"]]),
                       ("joint", result["views"])):
        found = np.array([[*r["dims"],r["volume_cm3"],r["rig_range_mm"]] for r in models])
        print(key,"worst_pct",np.round((abs(found/truth-1)*100).max(0),4).tolist())


def study(profile=False):
    views,holdout = [],[]
    for block,checks,c in stops():
        one = timed(lambda:edge_fit.refit(block,c),profile and len(views)==2)
        require(one.signatures==inspect(block),"eye_changed")
        views.append(one)
        holdout.append(checks)
        del block
    frozen = timed(lambda:edge_fit.freeze(views,confirmed=True,same_support=True),profile)
    require(frozen.digest==PLAN,"changed_plan")
    result = timed(lambda:constrained.review(frozen,holdout,independent=True),profile)
    got = timed(lambda:review_once.review(frozen,holdout,independent=True),profile)
    require(result==got,"changed_verdict")
    print("same accepted model and full evidence", frozen.digest)
    score(result)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--profile",action="store_true")
    study(**vars(p.parse_args()))
