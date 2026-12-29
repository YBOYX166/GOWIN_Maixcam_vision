"""Matched E97 development, immutable controls and unfiltered two-half veto."""
from hashlib import sha256
from pathlib import Path
import json
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"axis_refit"))
import predict_axis as parent
from predict_axis import (PARENT, CONTROL, SCOPE, fi, tr, np, d, measure, native, samples,
                          require, partition, write, canonical, sha, isolated, room)
from geometry_v11.v20 import axis_mass, metric_shape as metric

BACKUP = {"uniform":"slope", "precision":"slope", "reverse":"absolute", "mass":"refine"}
METHODS = (*CONTROL, *BACKUP)


def versions():
    sources = (Path(metric.__file__), Path(axis_mass.__file__),
               HERE/"predict_shape.py", HERE/"score_shape.py")
    return {**parent.versions(), **{p.relative_to(d.ROOT).as_posix():sha(p) for p in sources}}


def directory(tag):
    require(bool(re.fullmatch("[0-9]{2}", tag)), "local_run_id")
    path = d.ROOT/".sim_out/v20/metric_shape"/tag
    require(path.resolve() == path, "redirect")
    return path


def independent():
    return isolated() and not any(k.rsplit(".", 1)[-1] == "score_shape" for k in sys.modules)


def controls():
    require(independent(), "isolated_controls")
    old, graph, cam = parent.controls()
    root = parent.evidence.runpath(PARENT[0])
    frozen = root/"predictions.json"
    meta = json.loads(frozen.read_bytes())
    require(sha(frozen) == PARENT[1], "changed_parent")
    records = {}
    for uid, row in old.items():
        if not fi.triangles(uid, graph):
            continue
        header = partition(root, uid, meta["salt"], "obs")
        require(header is not None, "missing_member")
        records[uid] = dict(axis=row["refine"], precision=header.get("precision", {}))
    models, info = parent.geometry(records)
    # A detached matrix checkpoint cannot silently change a prior surface.
    for uid, row in old.items():
        for method in ("slope", "absolute"):
            if row["choice"][method] == "used":
                proposal, _ = fi.propose(uid, graph, models, info, cam, method)
                replay = tr.shape(proposal, cam)
                require(all(np.allclose(replay[k], row[method][k], rtol=1.e-10, atol=1.e-8)
                            for k in ("dims", "corners", "xyz")), "previous_information_changed")
    return old, graph, cam, {uid:r["precision"] for uid,r in records.items()}


def same_volume(a, b):
    return np.isclose(np.prod(a["dims"]), np.prod(b["dims"]), rtol=1.e-10, atol=1.e-10)


def transfer(uid, frames, old, cam, graph, precision):
    row = {m:old[uid][m] for m in CONTROL}
    row["choice"] = {}
    row["mass_votes"] = {}
    for name, prior in BACKUP.items():
        row[name], row["choice"][name] = row[prior], "no_model"
    if "dims" not in row["refine"]:
        return row
    initial, current, base = tr.anchors(frames, dict(cam))
    require(current is not None and base == row["refine"], "seed_changed")
    for name, prior in BACKUP.items():
        try:
            if name == "mass":
                candidate, votes = axis_mass.proposal(initial, frames, native=False)
                row["mass_votes"] = votes
            else:
                candidate, shift = metric.propose(uid, graph, old, precision, cam, name)
                require(shift <= 4. and same_volume(candidate, row[prior]), "metric_contract")
            proposal = tr.shape(candidate, cam)
            row[name] = parent.check_candidate(frames, current, base, proposal)
        except measure.NUMERIC as exc:
            row["choice"][name] = str(exc)[:75] or "rejected"
        else:
            row["choice"][name] = "used"
    return row


def start(tag):
    require(np.__version__ == "2.0.2" and independent() and native.connect(), "fitting_env")
    room()
    folder = directory(tag)
    folder.mkdir(exist_ok=True, parents=True)
    dest = folder/"predictions.json"
    require(not dest.exists() and not dest.with_suffix(".sha256").exists(), "already_sealed")
    source = versions()
    old, graph, cam, precision = controls()
    digest = sha256(canonical(precision)).hexdigest()
    salt = sha256(canonical([source, PARENT, METHODS, digest])).hexdigest()
    rows = {}
    for uid, frames, camera in samples():
        room()
        require(uid in old and uid not in rows and cam == camera and independent(), "roster")
        row = partition(folder, uid, salt, "pose")
        if row is None:
            row = transfer(uid, frames, old, cam, graph, precision)
            row = partition(folder, uid, salt, "pose", row)
        rows[uid] = row
        del frames
    require(rows.keys() == old.keys() and independent() and source == versions(), "changed")
    write(dest, dict(**SCOPE, source=source, salt=salt, parent=PARENT, methods=METHODS,
                     rows=rows, precision_sha256=digest, pairs=216, peak_mib=room()))


if __name__ == "__main__":
    start(*sys.argv[1:])
