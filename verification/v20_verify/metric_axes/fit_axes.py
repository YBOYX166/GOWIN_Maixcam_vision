"""Single-threaded E97 comparison of single-pose metric updates, no grade imports.

Run in a fresh -B process. Uses the two approved sessions, calibration audit
and unchanged packet reader, never an operator path or a sealed blind split.
"""
from collections import Counter
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
VERIFY = HERE.parent
sys.path[:0] = [str(VERIFY / "real_rim"), str(VERIFY / "registration"),
                str(VERIFY / "scale_axis"), str(VERIFY / "support_axis")]
import memory_guard as budget

if __name__ == "__main__":
    budget.restrict()

import observations as obs
from observations import d, tr, native, ungraded
import paired_scale
import axis_fit


METHODS = ("refine", "edge_scale", "surface_axis", "scale_or_refine", "axis_or_refine")
KIND = "e97_stereo_axis_development_v1"
PREFIX = "axis_prediction"


def version():
    return d.version(Path(__file__), HERE/"score_axes.py", Path(obs.__file__),
                     Path(tr.__file__), Path(budget.__file__), d.DRIVER/"grade.py",
                     Path(paired_scale.__file__), Path(axis_fit.__file__),
                     *(d.ROOT/"verification"/"v11_verify"/name for name in
                       ("field_lab_score.py", "field_terminal_score.py")))


def estimate(frames, cam):
    _, base, old = tr.anchors(frames, dict(cam))
    candidate, diagnostics = paired_scale.solve(frames, dict(cam), base)
    scale = tr.shape(candidate, cam)
    if base is not None:
        d.require(tr.shape(base.proposal, cam) == old, "scale_mutated_base")
    axis = tr.shape(axis_fit.estimate(frames, dict(cam), base), cam)
    if base is not None:
        d.require(tr.shape(base.proposal, cam) == old, "axis_mutated_base")
    # Score replacement as a separate arm. Do not credit it as standalone.
    if "dims" not in old:
        d.require("dims" not in scale and "dims" not in axis, "absent_anchor")
    return dict(refine=old, edge_scale=scale, surface_axis=axis,
                scale_or_refine=scale if "dims" in scale else old,
                axis_or_refine=axis if "dims" in axis else old,
                scale_info=tr.clean(diagnostics))


def predict():
    d.require(sys.dont_write_bytecode and not sys.flags.no_user_site and
              d.np.__version__ == "2.0.2" and ungraded() and native.connect()
              and d.cv2.getNumThreads() == 1, "prediction_environment")
    files = version()
    rows = {}
    for key, frames, camera in obs.samples():
        budget.free()
        d.require(ungraded() and key not in rows and
                  len(frames) == 8 and d.digest(frames) == key, "packet_identity")
        rows[key] = estimate(frames, dict(camera))
        d.require(d.digest(frames) == key, "mutation")
        del frames
        if len(rows) % 6 == 0:
            print("checked", len(rows), budget.peak(), flush=True)
    d.require(len(rows) == 27 and files == version() and ungraded(), "incomplete")
    for name in METHODS:
        print(name, dict(Counter(row[name].get("reason", "returned") for row in rows.values())))
    d.save(PREFIX, dict(kind=KIND, methods=METHODS, files=files, rows=rows,
                        accuracy_verified=False, development_only=True,
                        held_out=False, prediction_numpy=d.np.__version__))


if __name__ == "__main__":
    predict()
