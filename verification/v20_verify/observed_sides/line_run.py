"""Observe line strips, freeze all proposals, and leave labels for another process."""
from hashlib import sha256
from pathlib import Path
import re
import sys

import line_fit as lines
np = lines.np
HERE = Path(__file__).resolve().parent
ID = "stationary_stereo_lines_v1"
SCOPE = dict(schema=ID, blind=False, accuracy_verified=False, device=False,
             authority=False, diagnostic_only=True)


def directory(base, source, tag):
    if source not in ("vga", "hd") or not re.fullmatch("[0-9]{2}", tag):
        raise ValueError("invalid_id")
    path = base/".sim_out"/"v20"/"observed_lines"/source/tag
    if path.resolve() != path:
        raise ValueError("path_escape")
    return path


def versions(job):
    files = [HERE/n for n in ("strip_line.py","line_fit.py","line_run.py","line_score.py")]
    return dict(parent=job.versions(), scripts={p.name:sha256(p.read_bytes()).hexdigest() for p in files})


def vga_row(p, frames, old, cam):
    row = {m:old[m] for m in p.CONTROL}
    base = row["refine"]
    row.update(choice=dict.fromkeys(p.BRANCHES, "no_model"), checks={}, optical=False)
    row.update(dict.fromkeys(p.BRANCHES, base))
    if "dims" not in base:
        return row
    try:
        observed = lines.fit(frames,base["corners"],cam,row["checks"])
    except p.measure.NUMERIC as ex:
        row["choice"] = dict.fromkeys(p.BRANCHES,str(ex)[:75] or "missing_strip")
        return row
    _, current, checked = p.tr.anchors(frames,dict(cam))
    p.require(current is not None and checked == base, "changed_control")
    row["optical"] = True
    for arm in p.BRANCHES:
        try:
            if arm == "witness_q6":
                dims, xyz, _ = observed.lift(current.evidence.observed, cam, row["checks"])
            elif arm == "fixed_volume":
                dims, xyz, shift = observed.box.at_volume(base["corners"],np.prod(base["dims"]),cam)
                p.require(shift<=4., "outside_hull")
            else:
                raise RuntimeError("unregistered_method")
            box = p.tr.shape(p.measure.geometry(dims,xyz,cam),cam)
            row[arm] = p.parent.check_candidate(frames,current,base,box)
            row["choice"][arm] = "used"
        except p.measure.NUMERIC as ex:
            row["choice"][arm] = str(ex)[:75] or "declined"
    return row


def vga(tag):
    import predict_sides as p
    p.require(np.__version__ == "2.0.2" and p.parent.isolated() and p.native.connect(),"fitting_env")
    p.room()
    dest = directory(p.d.ROOT,"vga",tag)
    dest.mkdir(parents=True,exist_ok=True)
    path = dest/"predictions.json"
    p.require(not path.exists() and not path.with_suffix(".sha256").exists(), "already_sealed")
    pins = versions(p)
    old, _, cam = p.parent.controls()
    salt = p.token(pins)
    rows = {}
    for key, frames, camera in p.samples():
        p.room()
        p.require(key in old and key not in rows and camera == cam and p.parent.isolated(),"roster")
        result = p.partition(dest,key,salt,"pose")
        if result is None:
            result = p.partition(dest,key,salt,"pose",vga_row(p,frames,old[key],cam))
        rows[key] = result
        del frames
    p.require(rows.keys() == old.keys() and pins == versions(p) and p.parent.isolated(),"source_changed")
    p.write(path,dict(**SCOPE, scope="e97_development", synthetic=False, tag=tag, rows=rows,
                      pairs=216, parent=p.PARENT, methods=p.METHODS, source=pins, salt=salt,
                      peak_mib=p.room()))
    print('SEALED', tag, p.sha(path))


def hd_observe(h, still, base, cam):
    """Optical ratio can survive an unobservable Q6 scale, never the reverse."""
    h.require(len(still) == 8, "still_only")
    result = dict(shape=None, pose=None, tiles=[], reason="ok", support={})
    try:
        fit = lines.fit(still, base['corners'], cam, result['support'])
        result["shape"] = fit.box.in_seed_order(np.prod(base["dims"])).tolist()
    except h.work.measure.NUMERIC as ex:
        return dict(result, reason=str(ex)[:80] or "no_shape")
    # Exactly the per-address upper median used by constrained.readout.planes.
    # No neighbourhood is interpolated. No predicted depth enters the mask.
    q = h.matchcheck._anchor(still)
    try:
        _, xyz, tiles = fit.lift((q, q != 0), cam, audit=result["support"])
        result.update(pose=xyz.tolist(), tiles=tiles)
    except h.work.measure.NUMERIC as ex:
        result["reason"] = str(ex)[:80] or "no_scale"
    return result


def hd(tag):
    import hd_sides as h
    h.isolated()
    h.room()
    dest = directory(h.a.ROOT,"hd",tag)
    h.require(not dest.exists(), "fresh_destination")
    source = versions(h)
    ledger = h.controls()
    records = {}
    for name, stop, frames, cam in h.streams(ledger):
        if stop == 0:
            rows = []
        h.require(stop == len(rows) and name not in records, "observation_order")
        _, bases, origin = ledger[name]
        if stop < 3:
            rows.append(hd_observe(h, frames[:8], bases[stop], cam))
        else:
            records[name] = dict(source=origin, observations=rows,
                                 commitment=h.token(h.proposals(bases,rows,cam)))
        del frames
    h.isolated()
    h.require(list(records) == list(h.NAMES) and source == versions(h) and
              h.digest(h.OLD/"manifest.json") == h.PARENT, "incomplete_or_changed")
    h.room()
    dest.mkdir(parents=True)
    path = dest/"predictions.json"
    data = dict(**SCOPE, scope="hd_A", synthetic=True, tag=tag, parent=h.PARENT,
                arms=list(h.ARMS), records=records, source=source)
    h.a.write(path, h.io.text(h.hd._plain(data)))
    print("SEALED", tag, h.digest(path), "peak MiB", h.a.peak())


if __name__ == "__main__":
    mode, tag = sys.argv[1:]
    {"hd":hd, "vga":vga}[mode](tag)
