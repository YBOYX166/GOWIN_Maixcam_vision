"""Do planar reference observations predict periodic errors on another surface?

All spatial selections are blind to scores. No displacement or dimension is
corrected here. Input: only the E97 development roll, one burst at a time.
"""
from collections import Counter
from pathlib import Path
from hashlib import sha256
import json
import sys
import time
import psutil

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"axis_refit"))
import predict_axis as ctrl
from predict_axis import require, np
import phase
import patches


def check(target, amplitude):
    test = phase.hold(*target, amplitude)
    if not test["ok"]:
        return dict(reason=test["reason"])
    # Same held pixels, same planes, same amplitude, destroy only the phase.
    null = [phase.hold(*target, amplitude, salt=i) for i in (1,2,3,4,5)]
    require(all(a["ok"] and a["before"] == test["before"] for a in null), "switched_input")
    return dict(reason="ok", before=test["before"], after=test["after"],
                shuffled={k:float(np.median([r["after"][k] for r in null]))
                          for k in ("median","p95")})


def one(frames, model, cam):
    data = patches.sample(frames, model, cam)
    if "ground" not in data:
        return dict(reason="no_ground")
    early, late = data["ground"]
    first = phase.fit(*early)
    if not first["ok"]:
        return dict(reason="early_"+first["reason"])
    amp = first["amplitude"]
    # No sorting by amplitude, agreement between halves, side coverage or score.
    row = dict(reason="ok", amplitude=amp, ground=check(late,amp))
    row["other_amp"] = phase.fit(*late)["amplitude"]
    row["walls"] = [check(part[1],amp) for key,part in data.items() if key.startswith("wall_")]
    return row


def compare(groups):
    # One vote per placement. The two possibly visible walls are correlated.
    valid = [[t for t in g if t["reason"] == "ok"] for g in groups]
    result = dict(surfaces=Counter(t["reason"] for g in groups for t in g),
                  groups=sum(bool(g) for g in valid))
    if result["groups"]:
        for key in ("median","p95"):
            x = np.array([[np.mean([t[branch][key] for t in g])
                           for branch in ("before","after","shuffled")] for g in valid if g])
            lower = (x[:,1]<x[:,0]) & (x[:,1]<x[:,2])
            result[key] = dict(before_after_shuffled=np.median(x,axis=0).round(6).tolist(),
                               wins=int(lower.sum()), lost=int((x[:,1] > x[:,0]).sum()))
    return result


def main():
    require(ctrl.isolated() and np.__version__ == "2.0.2", "dev_environment")
    files = [Path(f) for f in (__file__,phase.__file__,patches.__file__)]
    def pin():
        return sha256(ctrl.canonical([ctrl.versions(),[ctrl.sha(f) for f in files]])).hexdigest()
    start = pin()
    seed, _, camera = ctrl.controls()
    folder = ctrl.d.ROOT/".sim_out"/"v20"/"phase_dev"/start
    require(folder.resolve()==folder, "output_path")
    folder.mkdir(parents=True,exist_ok=True)
    rows = {}
    for key, frames, cam in ctrl.samples():
        require(ctrl.isolated() and cam == camera and key in seed and key not in rows, "input")
        item = ctrl.partition(folder, key, start, "obs")
        if item is None:
            deadline = time.monotonic()+40.
            while psutil.virtual_memory().available < 2600*2**20 and time.monotonic()<deadline:
                time.sleep(2.)
            ctrl.room()
            stats = one(frames, seed[key]["refine"], cam)
            item = ctrl.partition(folder,key,start,"obs",stats)
        rows[key] = item
        del frames
    require(len(rows) == 27 and rows.keys() == seed.keys() and pin() == start
            and ctrl.isolated(), "incomplete")
    cases = [r for r in rows.values() if r["reason"] == "ok"]
    pairs = [(r["amplitude"], r["other_amp"]) for r in cases if r["other_amp"] is not None]
    n = len(pairs)
    agree = sum(a*b>0 for a,b in pairs)
    amp = [r["amplitude"] for r in cases]
    ground = compare([[r["ground"]] for r in cases])
    walls = compare([r["walls"] for r in cases])
    # Proceed to a separate geometry study only with independent wall support.
    # Eligibility is not permission to correct, calibrate or release.
    def improves(r):
        return r["groups"] >= 5 and all(
            2*r[m]["wins"] > r["groups"] for m in ("median","p95"))
    result = dict(scope="e97_dev", authority=False, scores=False, count=len(rows), pins=start,
                  pairs=n, sign_agreement=int(agree), ground=ground, wall=walls,
                  training=Counter(r["reason"] for r in rows.values()),
                  amplitude_p10_p50_p90=np.percentile(amp,[10,50,90]).round(6).tolist() if amp else [],
                  next_test=bool(n >= 5 and 4*agree >= 3*n and improves(ground) and improves(walls)),
                  peak_mib=ctrl.room())
    print(json.dumps(result, allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main()
