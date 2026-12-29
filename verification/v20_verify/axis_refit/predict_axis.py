"""E97 matched controls. Only the candidate may use filtered native rays."""
from collections import Counter
from pathlib import Path
from hashlib import sha256
from time import perf_counter
import json
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"face_information"))
import compare as evidence
from compare import (info, tr, d, fi, native, room, measure, PREVIOUS, duel_mv,
                     sha, canonical, require, np, partition, ungraded, samples, write)
from geometry_v11.v20 import axis_refit

PARENT = ("02", "fff7e7c24dcb267410e3e6bb5656bafe92294a1a52ee9b6bad945299e626e6bb")
TRANSFER = {"axis_slope":"slope", "axis_absolute":"absolute"}
CONTROL = ("refine", "slope", "absolute")
METHODS = (*CONTROL, "axis", *TRANSFER)
SCOPE = dict(scope="e97_development", blind=False, device=False, authority=False,
             accuracy_verified=False, operator_confirmed=False, synthetic=False)


def isolated():
    return ungraded() and not any(
        m.rsplit(".", 1)[-1] in {"score_axis", "score_information", "field_lab_score", "grade"}
        for m in sys.modules)


def versions():
    sources = (Path(axis_refit.__file__), HERE/"predict_axis.py", HERE/"score_axis.py")
    return {**evidence.bindings(), **{p.relative_to(d.ROOT).as_posix():sha(p) for p in sources}}


def directory(tag):
    require(bool(re.fullmatch("[0-9]{2}", tag)), "local_run_id")
    path = d.ROOT/".sim_out/v20/axis_refit"/tag
    require(path.resolve() == path, "redirect")
    return path


def controls():
    models, graph, camera = info.previous(*PREVIOUS)
    tag, seal = PARENT
    p = evidence.runpath(tag)/"predictions.json"
    require(p.resolve() == p and sha(p) == seal == p.with_suffix(".sha256").read_text().strip(),
            "control_snapshot")
    data = json.loads(p.read_bytes())
    require(isolated() and data["source"] == evidence.bindings() and
            data["prior"] == list(PREVIOUS) and data["methods"] == list(evidence.ARMS) and
            {k:r["refine"] for k,r in data["rows"].items()} == models and len(models) == 27
            and not data["authority"] and not data["blind"], "control_changed")
    return data["rows"], graph, camera


def check_candidate(frames, current, original, proposal):
    if current.zones is not None:
        current.zones.disjoint(proposal)
    result = duel_mv.validate(frames, current.chart, original, proposal, current.evidence,
                              current.proposal["method"])
    require(result == proposal, "validation_changed_model")
    return result


def first_pass(frames, old, cam, cycles):
    base = old["refine"]
    row = dict(axis=base, why="no_original_model", counts={}, precision={})
    if "dims" not in base:
        return row
    t = perf_counter()
    initial, current, repeated = tr.anchors(frames, dict(cam))
    require(current is not None and repeated == base, "ungated_seed")
    pair, row["counts"] = axis_refit.filter_evidence(frames, current.evidence, native=False)
    try:
        candidate = axis_refit.proposal(initial, pair)
        canonical_box = tr.shape(candidate, cam)
        row["axis"] = check_candidate(frames, current, base, canonical_box)
        row["why"] = "used"
    except measure.NUMERIC as ex:
        row["why"] = str(ex)[:75] or "numerical_refusal"
    if cycles:
        # A refused refit may still have an observed base shape. Do not
        # fabricate an additional view or a previously unobserved face.
        try:
            items = fi.observations(row["axis"], cam, *pair)
            row["precision"] = {method:items[method].p.tolist() for method in TRANSFER.values()}
        except measure.NUMERIC as ex:
            row["transfer_refused"] = str(ex)[:75] or "unobservable"
    row["duration_ms"] = round((perf_counter()-t)*1000., 3)
    return row


def geometry(rows):
    models = {uid:row["axis"] for uid, row in rows.items()}
    bearings = {}
    for uid, row in rows.items():
        if row["precision"]:
            out = {}
            for method in TRANSFER.values():
                precision = np.asarray(row["precision"][method])
                require(precision.shape == (3, 3) and np.all(np.isfinite(precision))
                        and np.allclose(precision.T, precision)
                        and np.linalg.eigvalsh(precision)[0] > 0., "information_matrix")
                out[method] = fi.leverage.Observation(np.asarray(models[uid]["dims"]), precision)
            bearings[uid] = out
    return models, bearings


def transfer(uid, frames, old, cam, graph, first, models, info_by_view):
    row = {m:old[m] for m in CONTROL}
    row["axis"] = first["axis"]
    row["choice"] = {"axis":first["why"]}
    cycles = fi.triangles(uid, graph)
    for name in TRANSFER:
        row[name], row["choice"][name] = row["axis"], "no_direct_cycle"
    if not cycles:
        return row
    _, current, base = tr.anchors(frames, dict(cam))
    require(current is not None and base == old["refine"], "seed_changed")
    for name, prior in TRANSFER.items():
        try:
            candidate, shift = fi.propose(uid, graph, models, info_by_view, cam, prior)
            require(shift <= 4., "beyond_local_guard")
            model = tr.shape(candidate, cam)
            row[name] = check_candidate(frames, current, base, model)
        except measure.NUMERIC as exc:
            row["choice"][name] = str(exc)[:75] or "rejected"
        else:
            row["choice"][name] = "used"
    return row


def start(tag):
    require(np.__version__ == "2.0.2" and isolated() and native.connect(), "fitting_env")
    room()
    folder = directory(tag)
    folder.mkdir(exist_ok=True, parents=True)
    dest = folder/"predictions.json"
    require(not dest.exists() and not dest.with_suffix(".sha256").exists(), "already_sealed")
    source = versions()
    salt = sha256(canonical([source, PARENT, METHODS])).hexdigest()
    old, graph, cam = controls()
    first, rows = {}, {}
    for uid, frames, camera in samples():
        room()
        require(uid in old and uid not in first and cam == camera and isolated(), "first_roster")
        item = partition(folder, uid, salt, "obs")
        if item is None:
            item = first_pass(frames, old[uid], cam, fi.triangles(uid, graph))
            item = partition(folder, uid, salt, "obs", item)
        first[uid] = item
        del frames
    require(first.keys() == old.keys(), "incomplete_obs")
    models, bearings = geometry(first)
    print("Single view", Counter(r["why"] for r in first.values()), "peak", room(), flush=True)
    for uid, frames, camera in samples():
        room()
        require(uid in old and uid not in rows and cam == camera and isolated(), "second_roster")
        row = partition(folder, uid, salt, "pose")
        if row is None:
            row = transfer(uid, frames, old[uid], cam, graph, first[uid], models, bearings)
            row = partition(folder, uid, salt, "pose", row)
        rows[uid] = row
        del frames
    require(rows.keys() == old.keys() and isolated() and source == versions(), "changed")
    output = dict(**SCOPE, source=source, salt=salt, parent=PARENT, methods=METHODS, pairs=216,
                  observations=first, rows=rows, peak_mib=room())
    write(dest, output)


if __name__ == "__main__":
    start(*sys.argv[1:])
