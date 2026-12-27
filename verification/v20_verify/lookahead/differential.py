"""Short synthetic-only differential test, no socket, display or device."""
import os
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
from dataclasses import fields, is_dataclass
import gc
from hashlib import sha256
import json
from multiprocessing import freeze_support
from pathlib import Path
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from fixture import TEST, w, np, packets, pack, batches
from geometry_v11.v20 import link
from geometry_v11.v20.interleave import CompiledDuplex
from geometry_v11.v20.lookahead import LookaheadStation
from geometry_v11.v20.resection import branch


def plain(x):
    if is_dataclass(x):
        return {col.name: plain(getattr(x, col.name)) for col in fields(x)}
    if isinstance(x, dict):
        return {k: plain(v) for k, v in x.items() if not k.endswith("_ms")}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    if isinstance(x, np.ndarray):
        return [str(x.dtype), list(x.shape), sha256(x.tobytes()).hexdigest()]
    if isinstance(x, np.generic):
        return x.item()
    return x


def seal(obj):
    return sha256(json.dumps(plain(obj), allow_nan=False, sort_keys=True).encode()).hexdigest()


def response(base, audit, options):
    # Full shared decision audit, geometry, all names in their original order
    # and every preprojected per-face probe ray. Ignore only timing fields.
    chosen = next((o.name for o in options if o.box is base), None)
    if base is not None and chosen is None:
        raise RuntimeError("unknown winner")
    return list(map(seal, (base, chosen, audit, options)))


def decode(dec, f, full, i):
    data = pack(f, full)
    # Logical unit-test timestamps emulate an already filled local buffer.
    # They are explicitly excluded from all elapsed-time and FPS measurements.
    at = .20+i*.010 if full else i*.024
    result = []
    for buf, n in batches(packets(data, seq=i+1), start=at, spacing=1.2e-6):
        result.extend(dec.batch(buf, n))
    if len(result) != 1 or result[0].full != full or result[0].crc != data[1][0]:
        raise ValueError("packet_reassembly")
    return result[0]


def run(view):
    import cv2
    import psutil
    sys.path.insert(0, str(HERE.parent/"optical_core"))
    import compare
    cv2.setNumThreads(1)
    frames, meta, receipt = compare.read("center_near", view)
    cam = meta["cam"]
    start = perf_counter()
    base, audit, options = branch.candidates(frames, cam)
    canonical = (perf_counter()-start)*1000.
    original = response(base, audit, options)
    path = compare.folder_name("center_near") / f"view{view:02d}" / "q6.bin"
    del frames
    gc.collect()
    dec = CompiledDuplex(TEST)
    station = LookaheadStation(TEST, cam, calibrated_id=TEST.calib_id)
    try:
        # Read only one original image in addition to the decoder's eight.
        # The geometry solver never receives a filename or a scene index.
        for full in (False, True):
            verify = sha256()
            with path.open("rb") as src:
                for i in range(8):
                    raw = src.read(w.COUNT*w.DTYPE.itemsize)
                    verify.update(raw)
                    f = np.frombuffer(raw,w.DTYPE).reshape(w.HEIGHT,w.WIDTH)
                    mark = station.accept(decode(dec, f, full, i))
                    if not full and (not mark or mark["compatible"] or station.task is not None):
                        raise RuntimeError("LIVE cannot publish")
                    if full and i < 7 and station.task is not None:
                        raise RuntimeError("incomplete burst")
                    del f, raw
                if src.read(1) or verify.hexdigest() != meta["q6"]:
                    raise RuntimeError("modified synthetic exposure")
        if station.task is None or station.collect.counts["matched"] != 8:
            raise RuntimeError("no joined burst")
        # Observe only the isolated worker result. No new corroborating LIVE
        # is sent. This fixture is not a camera clock or a publication test.
        item = station.task.result(timeout=12.)
        attempted = response(item.box, item.audit, item.options)
        if attempted != original:
            for key in set(item.audit) | set(audit):
                if not key.endswith("_ms") and seal(item.audit.get(key)) != seal(audit.get(key)):
                    print("audit difference", key, str(item.audit.get(key))[:220],
                          str(audit.get(key))[:220])
            raise RuntimeError(("decision_changed", [a == b for a, b in zip(attempted, original)]))
        if (item.first, item.last, item.end_tick, item.segment) != (1, 8, 8*648000, 0):
            raise RuntimeError("wrong_fence")
        processes = [psutil.Process(i) for i in (os.getpid(), station.pool._worker.pid,
                                                station.pool._other.pid)]
        peaks = [round(p.memory_info().peak_wset/2**20, 2) for p in processes]
        info = dict(view=view, source=receipt, matched=station.collect.counts["matched"],
                    canonical_ms=canonical, decisions=original, retained=len(options),
                    peaks_MiB=peaks, parallel=station.fit_history[-1])
        print(json.dumps(info, separators=(",",":")), flush=True)
        station.expire(5.)
        if station.result is not None or station.collect.segment != 1:
            raise RuntimeError("stale_result")
    finally:
        station.close()


if __name__ == "__main__":
    freeze_support()
    parser = argparse.ArgumentParser()
    parser.add_argument("view", type=int, choices=(0, 1, 2, 12))
    run(parser.parse_args().view)
