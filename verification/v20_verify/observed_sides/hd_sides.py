"""Freeze the new A-only optical observations before evaluating any LIVE data.

The old linked geometry supplies search coordinates. It already saw the eight
static exposures, so the second-half check is repeatability, not a holdout.
"""
from hashlib import sha256
from pathlib import Path
import json
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "constrained"))
import predict as a
from predict import digest, hd, io, np, require, work
from geometry_v11.v20 import matchcheck
if __package__:
    from . import lift_native as opt, trace_sides
else:
    import lift_native as opt
    import trace_sides


PARENT = "2477b134f6bdeb3565171852e7855e9a6d65ed6e8c7fac6f663ee23665a45bd7"
OLD = a.mobile.dest("prediction_constrained01")
ARMS = ("ratio", "scale", "joint", "native_pose", "shared_joint")
NAMES = tuple(f"{s}_{i}" for s in a.SUITES for i in range(1 if s == "shift_walk" else 3))
SCOPE = dict(schema="hd_sides_A_v1", parent=PARENT, synthetic=True, physical=False,
             blind=False, diagnostic_only=True, identity_verified=False,
             accuracy_verified=False, metric_authorized=False, arms=list(ARMS))


def room():
    require(a.peak() < 320 and a.psutil.virtual_memory().available > 2560*2**20,
            "postpone_low_memory")


def token(value):
    return sha256(json.dumps(hd._plain(value), allow_nan=False, sort_keys=True,
                             separators=(",", ":")).encode("ascii")).hexdigest()


def directory(tag):
    require(re.fullmatch(r"[0-9]{2}", tag), "run_id")
    return a.mobile.dest("prediction_hdsides"+tag)


def versions():
    sources = (HERE/"hd_sides.py", HERE/"score_hd_sides.py", Path(opt.__file__),
               Path(trace_sides.__file__), Path(opt.unscaled.__file__), Path(matchcheck.__file__))
    return dict(sources={p.relative_to(a.ROOT).as_posix():digest(p) for p in sources},
                numpy=np.__version__, opencv=opt.cv2.__version__)


def controls():
    path = OLD/"manifest.json"
    require(digest(path) == PARENT, "changed_A_manifest")
    meta = io.read(path)
    require(meta["suites"] == a.SUITES and meta["versions"] == a.sources()
            and meta["synthetic"] and not meta["physical"] and not meta["blind"], "wrong_A")
    out = {}
    for key, (filename, seal) in zip(NAMES, meta["trials"], strict=True):
        require(filename == key+".json" and digest(OLD/filename) == seal, "changed_A_row")
        row = io.read(OLD/filename)
        suite, index = key.rsplit("_", 1)
        body = work.Plan(row["frozen"].encode("utf8"), row["digest"]).unpack()
        candidates = body["fits"]["linked"]["candidates"]
        require(row["suite"] == suite and row["source"] == a.SUITES[suite]
                and row["index"] == int(index) and len(candidates) == 3 and body["diagnostic_only"]
                and row["digest"] == row["decision"]["detail"]["frozen"]
                and work.hd_probe.camera(body["cam"], require_hd=True) == row["cam"]
                and all(m["method"] == "walls" for m in candidates), "wrong_A_trial")
        out[key] = (row, candidates, seal)
    return out


def streams(ledger):
    for suite in a.SUITES:
        count = 4 if suite == "shift_walk" else 12
        tags = ledger[suite+"_0"][0]["slots"]
        require(len(set(tags)) == len(tags) == count, "wrong_A_slots")
        seen = 0
        for i, frames, cam, slot in a.inputs(suite):
            room()
            group, stop = divmod(i, 4)
            name = f"{suite}_{group}"
            require(i == seen < count and tags[i] == slot and len(frames) == 11, "slot_order")
            row = ledger[name][0]
            require(row["slots"] == tags and cam == row["cam"], "slot_binding")
            seen += 1
            yield name, stop, frames, cam
            del frames
        require(seen == count, "missing_slot")


def lengths(xyz):
    v = np.asarray(xyz, float)
    return np.linalg.norm(v[opt.BITS]-v[0], axis=1)  # H, bit 2, bit 4 (not sorted)


def observe(still, base, cam):
    """Optical ratio can survive an unobservable Q6 scale, never the reverse."""
    require(len(still) == 8, "still_only")
    result = dict(shape=None, pose=None, tiles=[], reason="ok", support={})
    try:
        guides, mapping = opt.silhouette(base["corners"], cam)
        fit = opt.reconstruct(opt.stationary(still, guides), mapping, cam)
        result["shape"] = fit.in_seed_order(np.prod(base["dims"])).tolist()
    except work.measure.NUMERIC as ex:
        return dict(result, reason=str(ex)[:80] or "no_shape")
    # Exactly the per-address upper median used by constrained.readout.planes.
    # No neighbourhood is interpolated. No predicted depth enters the mask.
    q = matchcheck._anchor(still)
    try:
        _, xyz, tiles = fit.lift((q, q != 0), cam, audit=result["support"])
        result.update(pose=xyz.tolist(), tiles=tiles)
    except work.measure.NUMERIC as ex:
        result["reason"] = str(ex)[:80] or "no_scale"
    return result


def _box(xyz, cam):
    return dict(work.hd_probe.geometry(dict(corners=xyz), cam), method="walls")


def resize(base, axes, cam):
    v = np.asarray(base["corners"])
    basis = (v[opt.BITS]-v[0])/lengths(v)[:, None]
    return _box(v.mean(0)+(opt.CORNERS*axes) @ basis, cam)


def proposals(bases, observations, cam):
    """Factorial comparison at fixed pose. Only native_pose moves the centre.
    Shared sizes require all three optical scales, never a selected subset.
    """
    require(len(bases) == len(observations) == 3, "three_stops")
    out = [{k:None for k in ARMS} for _ in bases]
    why = [dict.fromkeys(ARMS, obs["reason"]) for obs in observations]
    shared = []
    for i, (base, obs) in enumerate(zip(bases, observations)):
        why[i]["shared_joint"] = "missing_three_scales"
        if obs["shape"] is None:
            require(obs["pose"] is None and not obs["tiles"] and obs["reason"] != "ok", "orphan_scale")
            continue
        original = lengths(base["corners"])
        shape = np.asarray(obs["shape"], float)
        require(shape.shape == (3,) and np.isfinite(shape).all() and min(shape) > 0.
                and np.isclose(np.prod(shape), np.prod(original), rtol=1.e-8), "volume_drift")
        changes = {"ratio":shape}
        if obs["pose"] is not None:
            target = lengths(obs["pose"])
            factor = np.cbrt(np.prod(target)/np.prod(original))
            require(obs["reason"] == "ok" and len(obs["tiles"]) == 3
                    and sum(t >= 4 for t in obs["tiles"]) >= 2 and factor > 0.
                    and np.allclose(target, factor*shape, rtol=1.e-8), "unbound_shape")
            changes.update(scale=original*factor, joint=target, native_pose=None)
            # Align using the original bit convention, never the newly
            # measured ranking. Different stops may reverse bits 2 and 4.
            order = [0, 1, 2] if original[1] >= original[2] else [0, 2, 1]
            shared.append((target[order], order))
        else:
            require(not obs["tiles"] and obs["reason"] != "ok", "unbound_scale")
        for key, change in changes.items():
            try:
                out[i][key] = (_box(obs["pose"], cam) if key == "native_pose"
                               else resize(base, change, cam))
                why[i][key] = "proposed"
            except work.measure.NUMERIC as ex:
                why[i][key] = str(ex)[:80] or "invalid_candidate"
    if len(shared) == 3:
        common = np.median([v for v, _ in shared], axis=0)
        try:
            models = [resize(base, common[order], cam) for base, (_, order) in zip(bases, shared)]
            for i in range(3):
                out[i]["shared_joint"], why[i]["shared_joint"] = models[i], "proposed"
        except work.measure.NUMERIC as ex:
            for w in why:
                w["shared_joint"] = str(ex)[:80] or "invalid_shared"
    return out, why


def isolated():
    a.isolated()
    require(not any(m.split(".")[-1] in {"assess", "score_hd_sides", "score_height", "generate"}
                    for m in sys.modules), "prediction_only")


def predict(tag):
    isolated()
    room()
    dest = directory(tag)
    require(not dest.exists(), "fresh_destination")
    before = versions()
    ledger = controls()
    by_key = {k:[] for k in NAMES}
    records = {}
    for name, stop, frames, cam in streams(ledger):
        _, bases, source = ledger[name]
        rows = by_key[name]
        require(len(rows) == stop, "missing_stop")
        if stop < 3:
            rows.append(observe(frames[:8], bases[stop], cam))
        else:
            # The unchanged control proposal and LIVE checks are replayed
            # in the separate scoring process. No new empty-scene detector.
            records[name] = dict(source=source, observations=rows,
                                 commitment=token(proposals(bases, rows, cam)))
        del frames
    isolated()
    require(list(records) == list(NAMES) and versions() == before and
            digest(OLD/"manifest.json") == PARENT, "incomplete_or_changed")
    room()
    dest.mkdir()
    path = dest/"sides.json"
    a.write(path, io.text(dict(**SCOPE, tag=tag, versions=before, records=records)))
    print("SEALED", tag, digest(path), "peak MiB", a.peak())


if __name__ == "__main__":
    predict(*sys.argv[1:])
