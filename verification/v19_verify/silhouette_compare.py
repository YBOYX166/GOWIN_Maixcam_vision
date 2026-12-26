"""E97 development only. Compare global support geometry without a grading import.

The new solver gets a pair of quantized search rectangles, raw stereo, the
verified native evidence and camera calibration. No scene key, height, label,
tier or ground description can cross the solve boundary.
"""
from collections import Counter
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import dev_roll as d
import precision_benchmark as control
import ridgefit_graph
import vanishing_study as trial
from geometry_v11 import measure
from geometry_v11.optics import native
from geometry_v11.v19 import acquire

METHODS = ("refine", "silhouette", "if_observed")


def sources():
    digests = control.source()
    for file in (__file__, ridgefit_graph.__file__, trial.__file__):
        f = Path(file).resolve()
        digests[f.relative_to(d.ROOT).as_posix()] = sha256(f.read_bytes()).hexdigest()
    return digests


def predict(frames, camera):
    trace = {}
    try:
        state = acquire.cold(frames, camera, trace=trace, uprights=False)
    except measure.NUMERIC as error:
        return {m:dict(reason=str(error)[:72]) for m in METHODS} | {"support":{"reason":"no_roi"}}
    # Do not use the refined boundaries or the reference bank for the search.
    rects = trial.coarse(state.proposal)
    separate = {}
    start = perf_counter()
    try:
        proposal = trial.solve(native.Evidence(frames), dict(camera), frames, rects=rects, trace=separate)
    except measure.NUMERIC as error:
        proposal = dict(reason=str(error)[:72])
    else:
        d.require(proposal["diagnostic_only"] and proposal["accuracy_verified"] is False
                  and proposal["method"] == "vanishing_research" and "dims" in proposal,
                  "unexpected release")
    elapsed = (perf_counter()-start)*1e3
    ref = control._review(state,frames,"refine")
    info = {k:v for k,v in separate.items() if k in ("stereo_pairs","optical","rejected","retained")}
    info["elapsed_ms"] = round(elapsed,3)
    # The union policy is an experiment, never a way around a refusal. The
    # independent solver's unassisted score always keeps its own denominator.
    use = "dims" in proposal and "dims" in ref
    return dict(refine=ref, silhouette=proposal, if_observed=proposal if use else ref, support=info)


def main():
    before = sources()
    d.require(native.connect(), "missing verified optics")
    rows = {}
    for key, frames, cam in control.samples():
        rows[key] = predict(frames, cam)
    d.require(before == sources() and len(rows) == 27, "mixed inputs or code")
    for m in METHODS:
        print(m, dict(Counter(x[m].get("reason","ok") for x in rows.values())))
    times = [r["support"]["elapsed_ms"] for r in rows.values() if "elapsed_ms" in r["support"]]
    print("trial P50/P90/P95/max ms", d.summary(times))
    d.save("silhouette_predictions", dict(type="silhouette_dev", development_only=True,
           board=False, blind=False, accuracy_verified=False,
           source=before, methods=list(METHODS), rows=rows))


if __name__=="__main__":
    main()
