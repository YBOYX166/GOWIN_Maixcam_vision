"""Offline component comparison on all previously registered E97 appearance cycles.

Freeze the archive and every numerical proposal before reading any labels. Only
the actual CURRENT exposure has to validate a per-stop update. A separate
all-three counter requires the SAME dimensions to pass all three Q6 checks.
There is no operator or timing evidence, so none of these can be published.
"""
from hashlib import sha256
from pathlib import Path
import json
import sys

import e97_station as a
from geometry_v11.v20.turn_compare import common
from geometry_v11.v20 import face_information as fi
from geometry_v11.quality import repeat_projection as rp

np, need = a.d.np, a.need
ARMS = ("median", "slope", "common")
ARCHIVE = "fff7e7c24dcb267410e3e6bb5656bafe92294a1a52ee9b6bad945299e626e6bb"
TRIANGLE = {0: {1, 2}, 1: {2, 0}, 2: {0, 1}}


def inputs():
    models, graph, cam = a.previous(*a.CONTROL)
    folder = a.d.ROOT/".sim_out/v20/face_information/02"
    path = folder/"predictions.json"
    need(a.sha(path) == path.with_suffix(".sha256").read_text("ascii").strip()
         == ARCHIVE, "prior")
    doc = json.loads(path.read_bytes())
    need(doc["scope"] == "e97_dev" and not doc["blind"] and doc["prior"] == list(a.CONTROL)
         and {k: v["refine"] for k, v in doc["rows"].items()} == models, "archive")
    records = {}
    for k in models:
        if not fi.triangles(k, graph):
            continue
        data = json.loads((folder/(k+"_obs.json")).read_bytes())
        item = data["item"]
        need(item["token"] == doc["salt"] and item["stage"] == "obs"
             and item["exposure"] == k and data["pin"] == sha256(a._plain(item)).hexdigest(),
             "record")
        p = np.asarray(item["row"]["precision"]["slope"], float)
        records[k] = {"slope": fi.leverage.Observation(np.asarray(models[k]["dims"]), p)}
    return models, graph, cam, records


def version():
    files = (Path(__file__), Path(common.__file__), Path(fi.__file__), Path(rp.__file__),
             Path(fi.gram.__file__), Path(fi.leverage.__file__))
    return {**a.version(), **{f.relative_to(a.d.ROOT).as_posix(): a.sha(f) for f in files}}


def plans(models, graph, cam, records):
    shared, work = {}, {}
    for k in records:
        work[k] = []
        for u, v in fi.triangles(k, graph):
            keys = (u, v, k)
            name = tuple(sorted(keys))
            ordered = [models[i] for i in name]
            corners = [b["corners"] for b in ordered]
            if name not in shared:
                try:
                    size, _ = common.solve(corners, cam)
                except a.measure.NUMERIC:
                    size = None
                shared[name] = size
            arms = {}
            for method in ARMS:
                try:
                    if method == "slope":
                        props = {j: records[i] for j, i in enumerate(keys)}
                        candidate, shift = fi.propose(2, TRIANGLE, [models[i] for i in keys],
                                                      props, cam, method)
                    else:
                        dims = (shared[name] if method == "common" else
                                np.median([b["dims"] for b in ordered], axis=0))
                        need(dims is not None, "no_consensus")
                        candidate, shift = fi.gram.support(models[k], dims, cam)
                    need(rp.check(corners, candidate["dims"], cam)["compatible"], "other_projection")
                    arms[method] = (a.tr.shape(candidate, cam), shift)
                except a.measure.NUMERIC:
                    arms[method] = None
            work[k].append((keys, arms))
    need(len(shared) == 14 and len(work) == 11 and
         sum(map(len, work.values())) == 42, "changed_population")
    return work


def inspect(raw, cam, base, info, tasks):
    handoff = []
    box, state = a.stationary.reconstruct(raw, dict(cam), compact=True, handoff=handoff)
    need(state.get("floor_observed") and box and a.tr.shape(box, cam) == base, "changed_anchor")
    chart, evidence = a.fit.checked_anchor(handoff[0][1], box, cam)
    _, side = a._attach(raw, box, cam, evidence)
    need(np.allclose(info["slope"].p, side[2].p, rtol=1.e-10, atol=1.e-10), "stale_information")
    entries = []
    for ids, candidates in tasks:
        arm = {}
        for mode, pair in candidates.items():
            if pair is None:
                arm[mode] = dict(reason="projection_or_shape")
                continue
            model, move = pair
            try:
                a.fit._review(raw, chart, evidence, box, model, move)
            except a.measure.NUMERIC:
                arm[mode] = dict(reason="raw_review")
            else:
                arm[mode] = model
        entries.append(dict(ids=ids, **arm))
    return side, entries


def checked_stop(file, raw, cam, base, info, tasks, job):
    key = sha256(a._plain([job, cam, base, info["slope"].p.tolist(), tasks]))
    for f in raw:
        key.update(memoryview(f).cast("B"))
    token = key.hexdigest()
    if file.exists():
        need(file.resolve() == file and file.stat().st_size <= 65536, "checkpoint")
        saved = json.loads(file.read_bytes())
        item = saved["item"]
        need(saved["sha"] == sha256(a._plain([token, item])).hexdigest(), "stale_record")
        from geometry_v11.v19 import burst_fast
        model = dict(base, method=item["method"])
        mark, side = a._attach(raw, model, cam, burst_fast.evidence(raw))
        need(mark == item["mark"], "evidence_changed")
        return side, item["rows"]
    side, rows = inspect(raw, cam, base, info, tasks)
    item = dict(rows=rows, method=side[0]["method"], mark=a._side_digest(side[2], side[1]))
    data = a._plain(dict(item=item, sha=sha256(a._plain([token, item])).hexdigest()))
    need(len(data) <= 65536 and a.ungraded(), "checkpoint")
    with file.open("xb") as out:
        out.write(data)
    return side, rows


def dest(tag):
    return a.path(tag).with_name("cycles.json")


def predict(tag):
    need(a.ungraded() and np.__version__ == "2.0.2" and a.native.connect(), "environment")
    p = dest(tag)
    p.parent.mkdir(parents=True, exist_ok=True)
    need(not p.exists() and not p.with_suffix(".sha256").exists(), "overwrite")
    initial = version()
    models, graph, camera, records = inputs()
    work = plans(models, graph, camera, records)
    seen, proof, done = set(), {}, {}
    for k, raw, cam in a.samples():
        need(k not in seen and k in models and camera == cam and a.ungraded(), "input")
        seen.add(k)
        if k in work:
            peak = a.memory()
            file = p.with_name("cycle_%02d.json" % len(done))
            proof[k], done[k] = checked_stop(file, raw, cam, models[k], records[k], work[k], initial)
            print("current", len(done), "of", len(work), "MiB", peak, flush=True)
        del raw
    need(seen == set(models) and set(done) == set(work), "missing")
    # Recheck appearance links and all original observations, including each
    # ordering's frozen numerical matrices. Fail closed on even a single drift.
    for rows in done.values():
        for r in rows:
            boxes, prints, infos = zip(*(proof[k] for k in r["ids"]))
            graph, count = a.identity.link(prints, boxes, camera)
            need(count == 3 and graph == TRIANGLE, "appearance_changed")
            a.fit._records(boxes, infos, camera)
    need(initial == version() and a.ungraded(), "version")
    a.write(p, dict(archive=ARCHIVE, source=initial, group=done, scope=a.SCOPE,
                    arms=ARMS, peak_mib=a.memory()))


if __name__ == "__main__":
    predict(sys.argv[1])
