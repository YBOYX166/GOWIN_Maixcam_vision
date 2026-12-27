"""Read the 27 authorised VGA exposure groups once. Do not import scoring."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"real_joint"))
from field_fit import room, directory, sources, d, info, sha, PREVIOUS, write, ungraded
import observations
from geometry_v11 import measure
from geometry_v11.v20.continuity import borders, diagonal

req = d.require
np = d.np
ARMS = ("refine", "opposite", "translated")


def bindings():
    files = (Path(__file__), HERE/"center_score.py", Path(observations.__file__),
             Path(measure.__file__), Path(borders.__file__), Path(diagonal.__file__),
             d.DRIVER/"grade.py", d.DRIVER/"dev_roll.py")
    return {**sources(), **{p.relative_to(d.ROOT).as_posix():sha(p) for p in files}}


def relocate(base, alternative, camera):
    if "dims" not in alternative:
        return dict(reason=alternative["reason"])
    # Controlled comparison only: translate the entire box, not a substituted
    # range field on an unchanged 3D model.
    try:
        delta = np.asarray(alternative["xyz"]) - base["xyz"]
        return measure.geometry(base["dims"], np.asarray(base["corners"])+delta,
                                camera, alternative["xyz"])
    except measure.NUMERIC as ex:
        return dict(reason=str(ex)[:96] or "off_image")


def fit(run):
    room()
    destination = directory(run)
    req(not destination.exists() and ungraded() and "center_score" not in sys.modules and
        np.__version__ == "2.0.2", "isolated_predictions")
    code = bindings()
    reference, _, calibration = info.previous(*PREVIOUS)
    results = {}
    elapsed = []
    started = perf_counter()
    for uid, frames, camera in observations.samples():
        room()
        req(uid in reference and uid not in results and camera == calibration, "wrong_observation")
        record = reference[uid]
        seed = record if "dims" in record else None
        t = perf_counter()
        ans = diagonal.analyze(frames, camera, seed)
        elapsed.append(1000*(perf_counter()-t))
        req(not ans["metric_authorized"] and ans["diagnostic_only"], "unverified")
        fresh = ans["model"] or {"reason": ans["reason"]}
        results[uid] = dict(refine=record, opposite=fresh,
                            translated=relocate(record, fresh, camera),
                            diagnostic=info.tr.clean(ans.get("trace", {})))
        del frames
    peak = room()
    req(set(results) == set(reference) and len(results) == 27 and ungraded() and
        bindings() == code and peak < 225, "incomplete")
    print("reasons", Counter(i["opposite"].get("reason", "supported") for i in results.values()))
    destination.mkdir(exist_ok=False, parents=True)
    write(destination/"predictions.json",
          dict(scope="e97_dev", rows=results, checked=216, prior=PREVIOUS, arms=ARMS,
               publishable=False, blind=False, experiment="internal_crossing", sources=code,
               elapsed_s=perf_counter()-started, peak_mib=peak, check_ms=d.summary(elapsed)))
    print("sealed", sha(destination/"predictions.json"))


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("run")
    fit(**vars(ap.parse_args()))
