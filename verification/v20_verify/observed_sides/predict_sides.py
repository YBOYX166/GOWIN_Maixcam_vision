"""E97 development only. Two ablations share the same optical fit.

Only measured observations and frozen controls enter. No scoring here.
"""
from hashlib import sha256
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"axis_refit"))
import predict_axis as parent
from predict_axis import (require, room, d, PARENT, SCOPE, CONTROL, measure, tr, np,
                          canonical, sha, native, samples, partition, write)
import lift_native as opt
import trace_sides


BRANCHES = ("fixed_volume", "witness_q6")
METHODS = (*CONTROL, *BRANCHES)


def versions():
    paths = [HERE/"predict_sides.py", HERE/"grade_sides.py", Path(opt.__file__),
             Path(trace_sides.__file__), Path(opt.unscaled.__file__)]
    return {**parent.versions(), **{p.relative_to(d.ROOT).as_posix():sha(p) for p in paths}}


def directory(tag):
    require(bool(re.fullmatch("[0-9]{2}", tag)), "local_run_id")
    path = d.ROOT/".sim_out/v20/observed_sides"/tag
    require(path.resolve() == path, "redirected_output")
    return path


def token(paths):
    return sha256(canonical([PARENT, METHODS, paths, SCOPE])).hexdigest()


def sealed_input(frames, old, cam):
    row = {m:old[m] for m in CONTROL}
    base = row["refine"]
    row.update(choice={}, checks={}, optical=False)
    for name in BRANCHES:
        row[name] = base
        row["choice"][name] = "no_model"
    if "dims" not in base:
        return row
    try:
        guides, mapping = opt.silhouette(base["corners"], cam)
        measurements = opt.stationary(frames, guides)
        fit = opt.reconstruct(measurements, mapping, cam)
    except measure.NUMERIC as exc:
        row["choice"] = dict.fromkeys(BRANCHES, str(exc)[:75] or "unavailable")
        return row
    row["optical"] = True
    # First reproduce the original solution from precisely this exposure.
    _, current, checked = tr.anchors(frames, dict(cam))
    require(current is not None and checked == base, "changed_control")
    for name in BRANCHES:
        try:
            if name == "fixed_volume":
                spans, xyz, shift = fit.at_volume(base["corners"], np.prod(base["dims"]), cam)
                candidate = measure.geometry(spans, xyz, cam)
                require(shift <= 4. and np.isclose(np.prod(candidate["dims"]), np.prod(base["dims"]),
                        rtol=1.e-10, atol=0.), "volume_drift")
            else:
                dims, xyz, _ = fit.lift(current.evidence.observed, cam, audit=row["checks"])
                row["checks"]["physical"] = True
                candidate = measure.geometry(dims, xyz, cam)
            proposal = tr.shape(candidate, cam)
            row[name] = parent.check_candidate(frames, current, base, proposal)
        except measure.NUMERIC as exc:
            row["choice"][name] = str(exc)[:75] or "declined"
        else:
            row["choice"][name] = "used"
    return row


def start(tag):
    require(np.__version__ == "2.0.2" and parent.isolated() and native.connect(), "fitting_env")
    room()
    folder = directory(tag)
    folder.mkdir(exist_ok=True, parents=True)
    dest = folder/"predictions.json"
    require(not dest.exists() and not dest.with_suffix(".sha256").exists(), "already_sealed")
    source = versions()
    old, _, cam = parent.controls()
    salt = token(source)
    rows = {}
    for uid, frames, camera in samples():
        room()
        require(uid in old and uid not in rows and cam == camera and parent.isolated(), "roster")
        row = partition(folder, uid, salt, "pose")
        if row is None:
            row = sealed_input(frames, old[uid], cam)
            row = partition(folder, uid, salt, "pose", row)
        rows[uid] = row
        del frames
    require(rows.keys() == old.keys() and parent.isolated() and source == versions(), "changed")
    write(dest, dict(**SCOPE, source=source, salt=salt, parent=PARENT, methods=METHODS,
                     rows=rows, pairs=216, peak_mib=room()))


if __name__ == "__main__":
    start(*sys.argv[1:])
