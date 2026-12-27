"""One optional isolated continuity check, limited to offline HD diagnostics.

Only three unmerged corner sets, camera intrinsics and the six averaged
holdout eyes cross the anonymous pipe. No model fitting, LIVE or files.
The image-identity gate must run on the original arrays before copying.
"""
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import psutil

N = 1280 * 720
HEADER = 8192
MIB = 1024 ** 2


def need(ok, why):
    if not ok:
        raise ValueError(why)


def peak():
    mem = psutil.Process().memory_info()
    return getattr(mem, "peak_wset", mem.rss)


def room(limit):
    need(peak() < limit * MIB and psutil.virtual_memory().available > 3200 * MIB,
         "identity_memory")


def packet(visits, cam):
    from .. import continuity, hd
    eyes = [v.check for v in visits]
    continuity._input(cam, eyes)
    seeds = [dict(corners=v.initial["corners"]) for v in visits]
    header = json.dumps(hd._plain([cam, seeds]), separators=(",", ":"),
                        allow_nan=False).encode() + b"\n"
    need(len(header) <= HEADER, "identity_header")
    return b"".join([header] + [memoryview(img) if img.flags.c_contiguous else img.tobytes()
                                for pair in eyes for img in pair])


def unpack(raw):
    import numpy as np
    split = raw.index(b"\n") + 1
    need(split <= HEADER and len(raw) == split + 6*N, "identity_length")
    cam, seeds = json.loads(raw[:split])
    views = np.frombuffer(raw, dtype=np.uint8, offset=split).reshape(3, 2, 720, 1280)
    return seeds, cam, views


def once():
    # Keep this process lean. Loading the complete solver would import SciPy.
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from geometry_v11.v20 import continuity
    continuity.cv2.setNumThreads(1)
    room(60)
    raw = sys.stdin.buffer.read(HEADER + 6*N + 1)
    seeds, cam, eyes = unpack(raw)
    try:
        result = continuity.check(seeds, cam, eyes)
    except (ValueError, continuity.np.linalg.LinAlgError, continuity.cv2.error,
            FloatingPointError, KeyError, IndexError, TypeError, AttributeError) as exc:
        result = continuity._status("unresolved", str(exc)[:96] or "no_border_witness")
    room(60)
    print(json.dumps([sha256(raw).hexdigest(), result, peak()], allow_nan=False))


def reply(data, expected):
    need(len(data) < 65536, "identity_size")
    token, verdict, used = json.loads(data)
    need(token == expected and type(used) is int and 0 < used < 60*MIB, "identity_receipt")
    need(isinstance(verdict, dict) and verdict.get("diagnostic_only") is True
         and verdict.get("identity_verified") is False and verdict.get("accuracy_verified") is False
         and verdict.get("requires_external_witness") is True
         and verdict.get("status") in ("compatible", "unresolved", "conflict")
         and verdict.get("additional_veto") is (verdict["status"] != "compatible")
         and isinstance(verdict.get("reason"), str), "identity_verdict")
    return verdict, used


def check(visits, cam, usage):
    from .. import constrained
    need(type(usage) is dict and not usage, "identity_usage")
    if not all(v.initial is not None and v.ordinary for v in visits):
        usage.update(launched=False, peak_bytes=0, reason="missing_independent_seed")
        return constrained._identity(visits, cam)
    started = perf_counter()
    room(260)
    raw = packet(visits, cam)
    token = sha256(raw).hexdigest()
    room(260)
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
    env.pop("PYTHONPATH", None)
    try:
        call = subprocess.run(
            [sys.executable, "-B", "-P", "-X", "utf8", str(Path(__file__).resolve()), "--once"],
            input=raw, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True, timeout=3.,
            env=env, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError("identity_process_failed") from exc
    verdict, used = reply(call.stdout, token)
    room(260)
    usage.update(launched=True, peak_bytes=used, elapsed_ms=round(1000*(perf_counter()-started), 2))
    return verdict


if __name__ == "__main__":
    need(sys.argv[1:] == ["--once"], "pipe_only")
    once()
