"""Single-threaded E97 comparison of three VGA cold starts, no grade imports.

Run in a fresh -B process. Uses the two approved sessions, calibration audit
and unchanged packet reader, never an operator path or a sealed blind split.
"""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
VERIFY = HERE.parent
sys.path[:0] = [str(VERIFY / "real_rim"), str(VERIFY / "registration")]
import memory_guard as budget

if __name__ == "__main__":
    budget.restrict()

import observations as obs
from observations import d, tr, native, ungraded
from geometry_v11.quality.scoped_motion import Rays
from geometry_v11.v20.reentry import stationary

METHODS = ("refine", "stationary", "two_walls", "auto_scope")
KIND = "e97_registered_dev_only_2"


def version():
    return d.version(Path(__file__), HERE/"dev_score.py", Path(obs.__file__),
                     Path(tr.__file__), Path(budget.__file__), d.DRIVER/"grade.py")


def calibration():
    a = obs.studio_batch.archive
    _, cam, _, _ = a.station()
    meta = a.get(a.local(a.RESULTS/a.STATION/"summary.json"))
    wired, _, grid = a.decode(meta["binding"]["wired"])
    d.require(wired == meta["binding"] and sha256(grid).hexdigest() == wired["grid"], "grid")
    return cam, Rays(grid)


def estimate(frames, camera, rays):
    _, _, legacy = tr.anchors(frames, dict(camera))
    row = {"refine": legacy}
    for name, scope in (("stationary", None), ("two_walls", rays)):
        box, status = stationary.reconstruct(frames, dict(camera), rays=scope)
        row[name] = (tr.shape(box, camera) if box else
                     {"reason": status.get("combined", "unobserved")[:72]})
    # Directly execute the shipping dispatch as a fourth independent arm.
    box, status = stationary.target(frames, dict(camera), rays)
    row["auto_scope"] = (tr.shape(box, camera) if box else
                         {"reason": status.get("combined", "unobserved")[:72]})
    return row


def predict():
    d.require(sys.dont_write_bytecode and not sys.flags.no_user_site and
              d.np.__version__ == "2.0.2" and ungraded() and native.connect()
              and d.cv2.getNumThreads() == 1, "prediction_environment")
    files = version()
    calibrated, rays = calibration()
    rows = {}
    for key, frames, camera in obs.samples():
        budget.free()
        d.require(ungraded() and key not in rows and camera == calibrated and
                  len(frames) == 8 and d.digest(frames) == key, "packet_identity")
        rows[key] = estimate(frames, camera, rays)
        d.require(camera == calibrated and d.digest(frames) == key, "mutation")
        del frames
        if len(rows) % 6 == 0:
            print("checked", len(rows), budget.peak(), flush=True)
    d.require(len(rows) == 27 and files == version() and ungraded(), "incomplete")
    for name in METHODS:
        print(name, dict(Counter(row[name].get("reason", "returned") for row in rows.values())))
    d.save("e97_pair_fit", dict(kind=KIND, methods=METHODS, files=files, rows=rows,
                               accuracy_verified=False, development_only=True,
                               held_out=False, prediction_numpy=d.np.__version__))


if __name__ == "__main__":
    predict()
