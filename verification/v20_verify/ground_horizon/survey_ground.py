"""Read the original E97 development streams serially, emit anonymous counts.

No image, exposure ID, feature coordinates, ruler value or correction is saved.
A vanishing point consists of natural scene lines, not verified survey marks.
"""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"background"))
from inventory import prior, room, samples, ungraded, need, np, cv2
from geometry_v11.v20 import ground_horizon as audit


def seal():
    files = (Path(audit.__file__),Path(audit.optics.__file__),
             Path(audit.field_support.__file__),Path(__file__),HERE/"test_ground.py")
    return sha256(b"".join(sha256(f.read_bytes()).digest() for f in files)).hexdigest()


def quantiles(values):
    if not values:
        return None
    return np.round(np.percentile(values,[0.,50.,95.]),5).tolist()


def scan():
    room()
    cv2.setNumThreads(1)
    cv2.setRNGSeed(1103)
    need(ungraded(),"labels_loaded")
    locked = seal()
    models,_,camera = prior.info.previous(*prior.PREVIOUS)
    config = dict(camera,width=640,height=480)
    seen = set()
    states,ground,joint = Counter(),Counter(),Counter()
    stage = {mode:Counter() for mode in audit.MODES}
    sensitivity = {mode:[] for mode in audit.MODES}
    solid,all_halves,both,weak = 0,0,0,Counter()
    elapsed,counts = [],[]
    for k,frames,cam in samples():
        room()
        need(k in models and k not in seen and cam==camera and ungraded(),"unexpected_exposure")
        seen.add(k)
        known = models[k]
        box = None
        if "dims" in known:
            # The projections only remove the candidate and 24 px of margin.
            box = prior.measure.geometry(known["dims"],known["corners"],cam,known["xyz"])
            solid += 1
        begin = perf_counter()
        try:
            out = audit.diagnose(frames,config,box)
        except ValueError as error:
            if str(error)!="motion":
                raise
            states["motion"] += 1
        else:
            need(out["diagnostic_only"] and not (out["metric_authorized"] or
                 out["accuracy_verified"] or out["publishable"]), "unauthorized_result")
            need((out["candidate"] is not None)==(out["reason"]=="ok"),"inconsistent_decision")
            states[out["reason"]] += 1
            ground.update(out["ground"])
            all_halves += int(out["ground"]==["ok","ok"])
            both += int(all(t["vertical"]==t["horizontal"]=="ok" for t in out["tests"]))
            for t in out["tests"]:
                joint[t["joint"]] += 1
                counts.append(t["lines"])
                for mode in audit.MODES:
                    stage[mode][t[mode]] += 1
                    key = mode+"_sensitivity_px"
                    if key in t:
                        sensitivity[mode].append(t[key])
                        weak[mode] += int(t[key]>audit.LIMIT_PX)
        elapsed.append(1.e3*(perf_counter()-begin))
        del frames
    need(len(seen)==27 and seen==set(models) and solid==19 and
         sum(states.values())==27 and ungraded() and seal()==locked,"roster_drift")
    need(sum(joint.values())==4*(27-states["motion"])==len(counts) and
         2*sum(ground.values())==len(counts),"wrong_denominator")
    return dict(source=locked, diagnostic_only=True, publishable=False, metric_authorized=False,
                accuracy_verified=False, blind=False, device=False, exposures=216,
                scenes=states, half_windows=ground, both_floors=all_halves,
                four_views_both_directions=both, eye_halves=joint, families=stage,
                lines_min_med_p95=quantiles(counts),
                sensitivity={k:dict(count=len(x), weak=weak[k],
                             min_med_p95_px=quantiles(x)) for k,x in sensitivity.items()},
                peak_mib=room(), latency_min_med_p95_ms=quantiles(elapsed))


if __name__=="__main__":
    print(json.dumps(scan(),allow_nan=False,sort_keys=True))
