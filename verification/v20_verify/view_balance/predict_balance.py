"""One E97 comparison, with immutable per-observation checkpoints. No labels."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import json
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "real_joint"))
from field_fit import d, base, info, PREVIOUS, sha, write, room as memory_limit
from observations import ungraded, samples, memory, native, tr, measure
from predict import duel_mv
from geometry_v11.v20 import view_balance as vb

ARMS = ("refine", "closed", *vb.METHODS)
require = d.require


def room():
    require(memory() > 3., "memory_busy")
    high = memory_limit()
    require(high < 235., "resident_limit")
    return high


def version():
    import field_fit
    files = (Path(__file__), HERE/"grade_balance.py", Path(vb.__file__), Path(field_fit.__file__))
    return dict(base.sources(), **{p.relative_to(d.ROOT).as_posix(): sha(p) for p in files})


def canonical(data):
    return json.dumps(data, default=d.plain, allow_nan=False, sort_keys=True,
                      separators=(",", ":")).encode("ascii")


def folder(run):
    return info.directory("balance_" + run)


def checkpoint(work, uid, token, row=None):
    require(len(uid) == 64 and all(k in "0123456789abcdef" for k in uid), "bad_exposure")
    path = work / (uid + ".json")
    require(path.resolve() == path and path.parent == work, "unsafe_checkpoint")
    if row is not None:
        item = dict(exposure=uid, frozen=token, row=row)
        with path.open("xb") as dst:
            dst.write(canonical(dict(data=item, sha256=sha256(canonical(item)).hexdigest())))
    if not path.exists():
        return None
    require(path.stat().st_size <= 2**17, "bad_size")
    raw = json.loads(path.read_bytes())
    item = raw["data"]
    require(sha256(canonical(item)).hexdigest() == raw["sha256"]
            and item["exposure"] == uid and item["frozen"] == token, "checkpoint_changed")
    return item["row"]


def compare(uid, frames, models, graph, cam):
    first = models[uid]
    cycles = vb.triad.triangles(uid, graph)
    row = dict(refine=first, cycles=len(cycles), choice={}, proposal_ms={}, shift_px={})
    if not cycles:
        for arm in ARMS[1:]:
            row[arm], row["choice"][arm] = first, "no_direct_cycle"
        return row
    # No access to any other visit's image here. Every changed triplet has
    # to satisfy the original stereo, reprojection, and range tests again.
    _, current, anchor = tr.anchors(frames, dict(cam))
    require(anchor == first and current is not None, "prior_geometry_changed")
    ev = native.Evidence(frames)
    for arm in ARMS[1:]:
        t0 = perf_counter()
        try:
            if arm == "closed":
                estimate, shift = vb.triad.propose(uid, graph, models, cam, arm)
            else:
                estimate, shift, _ = vb.propose(uid, graph, models, cam, arm)
            row["proposal_ms"][arm] = 1e3 * (perf_counter() - t0)
            candidate = tr.shape(estimate, cam)
            verified = duel_mv.validate(frames, current.chart, first, candidate, ev,
                                        current.proposal["method"])
        except measure.NUMERIC as e:
            row[arm], row["choice"][arm] = first, str(e)[:80] or "rejected"
        else:
            require(verified == candidate, "invalid_geometry")
            row[arm], row["choice"][arm] = verified, "used"
            row["shift_px"][arm] = float(shift)
    return row


def predict(run):
    room()
    require(ungraded() and "grade_balance" not in sys.modules and native.connect()
            and d.np.__version__ == "2.0.2", "wrong_process")
    frozen = version()
    token = sha256(canonical([frozen, PREVIOUS, ARMS])).hexdigest()
    models, graph, camera = info.previous(*PREVIOUS)
    out = folder(run)
    out.mkdir(exist_ok=True, parents=True)
    require(all(f.name in {k+".json" for k in models} for f in out.iterdir()), "use_new_folder")
    resumed, rows = 0, {}
    for uid, frames, cam in samples():
        room()
        require(uid in models and uid not in rows and cam == camera, "different_development_roll")
        row = checkpoint(out, uid, token)
        if row is None:
            row = checkpoint(out, uid, token, compare(uid, frames, models, graph, cam))
        else:
            resumed += 1
        require(row["refine"] == models[uid], "checkpoint_mismatch")
        rows[uid] = row
        del frames
    require(set(rows) == set(models) and version() == frozen and ungraded(), "incomplete_prediction")
    for arm in ARMS[1:]:
        print(arm, Counter(r["choice"][arm] for r in rows.values()))
    peak = room()
    print("max_mib", peak, "resumed", resumed)
    write(out/"predictions.json", dict(rows=rows, versions=frozen, arms=ARMS, prior=PREVIOUS,
          scope="e97_dev", checked=216, peak_mib=peak, blind=False, board=False, publishable=False,
          operator_confirmed=False, checkpoint_id=token))


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("run")
    predict(p.parse_args().run)
