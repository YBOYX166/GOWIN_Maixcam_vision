"""Observe the locked VGA development models, no future frames or dimensions."""
from collections import Counter
import json
from pathlib import Path
import sys
import time

BASE = Path(__file__).resolve().parent
sys.path.insert(0,str(BASE.parent/"background"))
from inventory import prior, room, samples, ungraded, need, np, cv2
from geometry_v11.v20 import stop_advice as advice


def scan():
    cv2.setNumThreads(1)
    need(ungraded(), "labels_loaded")
    models,_,camera = prior.info.previous(*prior.PREVIOUS)
    seen = set()
    states, counts, timing = Counter(), Counter(), []
    for key, frames, cam in samples():
        room()
        need(ungraded() and key in models and key not in seen and cam==camera, "wrong_exposure")
        seen.add(key)
        model = models[key]
        if "dims" in model:
            cfg = dict(cam, width=640, height=480)
            inputs = [(v["disp_q"],v["conf"]) for v in frames[-4:]]
            began = time.perf_counter()
            try:
                one = advice.inspect(model,cfg,inputs[-1:])
                elapsed = (time.perf_counter()-began)*1000.
                four = advice.inspect(model,cfg,inputs)
            except ValueError as exc:
                states["skip_"+str(exc)[:48]] += 1
            else:
                timing.append(elapsed)
                states[one["status"]] += 1
                for name in ("native_roof","native_walls","geometry","insufficient","watch"):
                    counts[name] += int(one[name])
                counts["any_top_probes"] += int(0 in one["faces"])
                counts["top_supported"] += one["faces"].get(0,{}).get("support",0)
                counts["top_agrees"] += one["faces"].get(0,{}).get("agrees",0)
                counts["four_roof"] += int(four["native_roof"])
                counts["different_roof"] += int(four["native_roof"]!=one["native_roof"])
            del inputs
        else:
            states["no_model"] += 1
        del frames
    need(len(seen)==27 and seen==set(models) and ungraded() and sum(states.values())==27,"wrong_roster")
    return dict(checked=len(timing), peak_MiB=room(), counts=counts, states=states,
                runtime_ms=np.round(np.percentile(timing,[50,95]),3).tolist() if timing else [],
                diagnostic_only=True, metric_authorized=False, accuracy_verified=False)


if __name__=="__main__":
    print(json.dumps(scan(),allow_nan=False,sort_keys=True))
