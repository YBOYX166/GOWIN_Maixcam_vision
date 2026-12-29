"""Precommit sparse, one-frame Q6 alternatives on all 63 LIVE exposures.

Projected footprints choose evaluation addresses only. Neither expected
depth nor object geometry enters the estimators. Only save code differences.
"""
from base64 import b64encode, b64decode
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil
import sys
from time import perf_counter
import zlib

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "observed_sides"))
import hd_sides as source
from hd_sides import a, np, digest, require
if __package__:
    from . import opposite, native_mode
else:
    import opposite
    import native_mode

wire = a.wire
METHODS = ("native", "near", "wide", "both", "mode", "agreement")
LIVE = "c60878d406b8f0a1014ed39234a6a1468412de8294a24d8318ecfee64342d34e"
ORIGINAL = HERE.parent/"surface_check"/"live.json"
SCOPE = dict(schema="native_votes_v1", parent=source.PARENT, grid=LIVE,
             methods=list(METHODS), synthetic=True, blind=False, device=False,
             authority=False, diagnostic_only=True, emitted_frames=0)
LIMIT = 25000
MIB = 1 << 20


def budget():
    source.room()
    return a.peak()


def directory(tag):
    require(re.fullmatch("[0-9]{2}", tag), "local_run_id")
    root = a.ROOT/".sim_out"/"v20"/"paired_votes"/tag
    require(root == root.resolve(), "redirected_output")
    return root


def export(path, payload):
    data = (json.dumps(payload, allow_nan=False, sort_keys=True, separators=(",", ":"))+"\n").encode()
    require(len(data) <= 8*MIB and path == path.resolve(), "bounded_local_report")
    require(shutil.disk_usage(path.parent).free > 3*1024*MIB, "disk_space")
    with path.open("xb") as output:
        output.write(data)
    return digest(path)


def versions():
    return {**source.versions(), **{name:digest(HERE/name) for name in (
        "predict_votes.py", "audit_votes.py", "ray_votes.py", "native_mode.py", "opposite.py")}}


def _addresses(probes, frame, cam, sha, t):
    """Same addresses and binding as surface_check, no expected depth."""
    q = frame["disp_q"]
    f = frame["conf"] & wire.CONF_LIVE
    ids = []
    for name, probe in probes.items():
        for face in probe.faces:
            y, x = face.y, face.x
            values, flags = q[y, x], f[y, x]
            keep = wire.reliable(values, flags) & (values > 64*cam["d_cx"]) & (x-values/64. >= 5.)
            x, y, values, flags = (p[keep] for p in (x, y, values, flags))
            sha.update(f"{name}/{face.axis}/{t}/{len(values)}".encode("ascii")+b"\0")
            for array, fmt in ((x,"<u2"), (y,"<u2"), (values,"<u2"), (flags,"u1")):
                sha.update(np.ascontiguousarray(array, dtype=fmt))
            ids.append(y.astype(np.int32)*1280+x.astype(np.int32))
    y, x = np.divmod(np.unique(np.concatenate(ids)), 1280)
    require(0 < len(x) <= LIMIT, "address_count")
    return x, y


def stream():
    budget()
    a.isolated()
    ledger = source.controls()
    require(digest(ORIGINAL) == LIVE, "lost_probe_pin")
    sites = {k:v["sparse_live_digest"] for k,v in json.loads(ORIGINAL.read_bytes())["visits"].items()}
    seen = 0
    for key, stop, frames, cam in source.streams(ledger):
        if stop != 3:
            model = ledger[key][1][stop]
            name = "/".join([*key.rsplit("_",1), str(stop)])
            full, _ = a.work.upright.window.support(model, cam)
            probes = {"old":a.work.hd_probe.prepare_q6(cam, model), "full":full}
            h = sha256(name.encode("ascii"))
            for t, frame in enumerate(frames[8:]):
                require(frame.shape == (720,1280) and frame.dtype == wire.DTYPE and
                        not frame.flags.writeable, "station_format")
                x, y = _addresses(probes, frame, cam, h, t)
                yield seen, name, t, frame, cam, model, x, y
                seen += 1
                del frame
            require(h.hexdigest() == sites[name], "altered_samples")
        del frames
    require(seen == 63 and digest(source.OLD/"manifest.json") == source.PARENT
            and digest(ORIGINAL) == LIVE, "incomplete_input")
    a.isolated()
    budget()


def candidates(q6, valid, x, y, dc):
    # Queries are independent; the same call also accepts a full raster.
    start = perf_counter()
    near, wide, both = opposite.restore(q6, valid, x, y)
    turn = perf_counter()
    mode = native_mode.restore(q6, valid, x, y)
    end = perf_counter()
    base = q6[y,x]
    require(valid[y,x].all(), "unreliable_query")
    both_agree = ((both != base) & (mode != base) &
                  (abs(mode.astype(np.int32)-both) <= opposite.FAMILY))
    values = (base, near, wide, both, mode, np.where(both_agree, mode, base))
    result = {}
    for key, v in zip(METHODS, values, strict=True):
        require(v.shape == x.shape and v.dtype == np.uint16, "wrong_output")
        use = (v > max(0,dc*64)) & (v < 96*64) & (x-v/64. >= 5.)
        result[key] = np.where(use, v, base)
    return result, [(turn-start)*1.e3, (end-turn)*1.e3]


def pack(codes):
    """Zero is a no-change marker on disk only. Zero is never a valid candidate."""
    base = codes["native"]
    delta = np.stack([np.where(codes[k] == base, 0, codes[k]) for k in METHODS[1:]])
    return b64encode(zlib.compress(delta.astype("<u2").tobytes())).decode("ascii")


def unpack(blob, base, x, dc):
    require(0 < len(base) <= LIMIT and base.shape == x.shape, "patch_length")
    size = 2*(len(METHODS)-1)*len(base)
    reader = zlib.decompressobj()
    block = reader.decompress(b64decode(blob, validate=True), size+1)
    require(len(block) == size and reader.eof and not reader.unused_data and
            not reader.unconsumed_tail, "corrupt_patch")
    codes = {"native":base}
    rows = np.frombuffer(block, "<u2").reshape(len(METHODS)-1, -1)
    for key, repl in zip(METHODS[1:], rows, strict=True):
        require(not np.any(repl == base), "redundant_replacement")
        codes[key] = np.where(repl, repl, base)
    for values in codes.values():
        require(((values > max(0.,dc*64)) & (values < 6144)
                 & (x-values/64. >= 5.)).all(), "changed_coverage")
        values.flags.writeable = False
    return codes


def stamp(x, y, codes):
    h = sha256()
    for arr in (x, y, *(codes[n] for n in METHODS)):
        h.update(np.ascontiguousarray(arr, "<u2"))
    return h.hexdigest()


def predict(tag):
    a.isolated()
    dest = directory(tag)
    require(not dest.exists(), "fresh_directory")
    pins = versions()
    receipts, times = [], []
    for idx, name, t, frame, cam, model, x, y in stream():
        q = frame["disp_q"]
        dc = cam["d_cx"]
        valid = wire.reliable(q, frame["conf"] & wire.CONF_LIVE)
        valid &= q > 64.*dc
        valid &= q <= 64*(np.arange(q.shape[1], dtype=np.int32)-5)
        valid.flags.writeable = False
        codes, elapsed = candidates(q, valid, x, y, dc)
        blob = pack(codes)
        signature = stamp(x, y, codes)
        require(signature == stamp(x, y, unpack(blob, q[y,x], x, dc)), "storage_roundtrip")
        require(len(receipts) == idx, "reordered_frame")
        receipts.append([name, t, len(x), signature, blob])
        times.append(elapsed)
        del frame, q, valid
    require(len(receipts) == 63 and pins == versions(), "incomplete_run")
    output = dict(**SCOPE, tag=tag, files=receipts, source=pins,
                  sites=sum(row[2] for row in receipts), peak_mib=budget(),
                  algorithm_ms=np.percentile(times, [50, 95, 100], axis=0).round(4).tolist())
    dest.mkdir(parents=True)
    path = dest/"index.json"
    print("SEALED", tag, export(path, output), "sites", output["sites"], "bytes", path.stat().st_size,
          "peak", output["peak_mib"], "ms", output["algorithm_ms"])


def verified(tag, seal):
    path = directory(tag)/"index.json"
    require(path == path.resolve() and path.stat().st_size <= 8*MIB and digest(path) == seal,
            "modified_snapshot")
    frozen = json.loads(path.read_bytes())
    require(frozen["tag"] == tag and frozen["source"] == versions()
            and all(frozen[k] == v for k,v in SCOPE.items()) and len(frozen["files"]) == 63
            and frozen["sites"] == sum(row[2] for row in frozen["files"]), "manifest")
    return frozen


def data_rows(tag, manifest):
    require(manifest["tag"] == tag, "wrong_run")
    for idx, name, t, frame, cam, model, x, y in stream():
        entry = manifest["files"][idx]
        require(entry[:3] == [name,t,len(x)], "reordered_frame")
        codes = unpack(entry[4], frame["disp_q"][y,x], x, cam["d_cx"])
        require(entry[3] == stamp(x, y, codes), "changed_values")
        yield idx, name, t, frame, cam, model, codes, x, y
        del frame


if __name__ == "__main__":
    predict(*sys.argv[1:])
