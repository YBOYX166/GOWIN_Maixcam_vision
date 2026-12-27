"""Frozen single-visit analysis of the synthetic OSH4 optics challenge only."""
import argparse
from collections import Counter
import os
from pathlib import Path
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
sys.path.insert(0, str(HERE.parent/"lens_turn"))
import lens_predict as lp
import cv2
from geometry_v11.v20 import perimeter

cv2.setNumThreads(1)
SEAL = "8803fa3712152e7665360bd32a55d32a42761bd1b7ffebfba8b0fbb1e7cb2d23"
PRIOR = "e5ee8d393b4ce536ff6f0d13b9051bff051825501158c1b186835bc0e6cd731b"
ARMS = (*perimeter.ARMS, "perimeter")


def versions():
    package = Path(perimeter.__file__).parent
    files = [Path(__file__), *package.glob("*.py"), Path(lp.__file__),
             lp.PKG.parent/"udp_contest_v9.py"]
    files += [lp.PKG/(name+".py") for name in
              ("measure", "panels", "joint/lines", "optics/projective", "v20/hd_probe",
               "v20/wire", "v20/hd")]
    return {p.relative_to(lp.ROOT).as_posix():lp.fingerprint(p) for p in files}


def policy(row):
    # Predetermined policy. No access to other turns or previous answers.
    # Keep the printed and gravity-free analyses as separate ablations.
    for key in ("folds", "outline", "acquire"):
        if row[key]["model"] is not None:
            return dict(row[key], choice=key)
    return dict(model=None, reason="no_confirmed_model", choice=None)


def predict(output):
    lp.require(not any(x in sys.modules for x in ("score", "lens_grade")), "separate_process")
    prior = lp.where("lens_first")/"measure.json"
    lp.require(lp.fingerprint(prior) == PRIOR, "prior")
    snapshot = lp.read(prior)
    lp.require(snapshot["synthetic"] and not snapshot["physical"] and not snapshot["blind"]
               and snapshot["instrument"] == SEAL and len(snapshot["poses"]) == 8, "prior_scope")
    root = lp.where(output)
    lp.require(not root.exists(), "already_exists")
    stamp = versions()
    rows = []
    for index, frames, cam, tag in lp.load("lens_ring_b", SEAL):
        lp.require(index == len(rows) and cam == snapshot["cam"], "order")
        saved = snapshot["poses"][index]
        lp.require(saved["slot"] == tag, "other_exposure")
        # Never use an earlier failed fit, associations, labels or raw parameters.
        anchor = saved["panel"]["model"] or saved["surface"]["model"]
        t = perf_counter()
        options = perimeter.propose(frames, dict(cam), anchor)
        options["perimeter"] = policy(options)
        rows.append(dict(slot=tag, **options, elapsed_ms=1000.*(perf_counter()-t)))
        del frames
    lp.require(len(rows) == 8 and len(set(r["slot"] for r in rows)) == 8, "catalogue")
    lp.require(stamp == versions() and lp.fingerprint(prior) == PRIOR, "modified_source")
    vertices = {}
    for arm in ARMS:
        seq = [row[arm]["model"] for row in rows]
        vertices[arm] = [model["corners"] if model is not None else None for model in seq]
        print(arm, Counter(row[arm]["reason"] for row in rows))
    print("policy", [r["perimeter"]["choice"] for r in rows])
    report = lp.hd._plain(dict(synthetic=True, physical=False, calibrated_station=False,
                               blind=False, using_reference=False, accuracy_verified=False,
                               instrument=SEAL, prior=PRIOR, arms=ARMS, sources=stamp,
                               cam=cam, poses=rows, vertices=vertices))
    root.mkdir()
    dest = root/"measure.json"
    lp.write(dest, lp.text(report))
    print("PREDICT", output, lp.fingerprint(dest))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    predict(**vars(parser.parse_args()))
