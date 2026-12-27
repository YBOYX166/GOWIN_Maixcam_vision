"""Short sequential wire comparison. No sockets, native build, or real cameras."""
from argparse import ArgumentParser
from collections import defaultdict
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from struct import pack
from time import perf_counter
import ctypes
import json
import os
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT/"software/host_pc"))
import cv2
import numpy as np
import psutil
from geometry_v11.v20 import viewer, compact_view as codec, wire

cv2.setNumThreads(1)


def check(value, note):
    if not value:
        raise ValueError(note)


def room():
    check(psutil.virtual_memory().available > 3*1024**3, "memory_busy")
    if os.name == "nt":
        mm = (ctypes.c_uint64 * 8)()
        mm[0] = ctypes.sizeof(mm)
        check(ctypes.windll.kernel32.GlobalMemoryStatusEx(mm) and mm[4] > 8*1024**3, "commit_busy")
    check(cv2.getNumThreads() == 1, "not_serial")


@contextmanager
def js():
    cmd = ["node", "--max-old-space-size=32", str(HERE/"decode.cjs")]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    try:
        yield p
        p.stdin.write(pack("<I", 0))
        p.stdin.close()
        check(p.wait(timeout=5) == 0, "decoder_failed")
    finally:
        if p.poll() is None:
            p.terminate()
            p.wait(timeout=5)
        p.stdin.close()
        p.stdout.close()


def synthetic():
    # Cover 5-bit trust combinations, trusted zero index, all Q6 codes, and a
    # literal-only fallback. No actual measurements or images in the fixture.
    shape = (wire.HEIGHT, wire.WIDTH)
    rand = np.random.default_rng(647)
    for n in range(6):
        if n == 5:
            q = rand.integers(1, 6144, size=shape, dtype="u2")
            mask = rand.integers(0, 2, size=shape, dtype="u1").astype(bool)
        elif n == 4:
            q = np.full(shape, 65535, "u2")
            mask = np.zeros(shape, bool)
        else:
            q = (np.arange(wire.COUNT, dtype="u4") % 6143 + 1 + n).clip(max=6143)
            q = q.astype("u2").reshape(shape)
            mask = np.ones(shape, bool)
            mask[:, n::11] = False
        gray = ((q >> 5).astype("u1") & 15)*17
        yield "analytic", q, mask, gray


def optical():
    # Each suite is pinned to a synthetic development acquisition by digest.
    # The camera, proposal, truth, labels and material names are never needed.
    sys.path.insert(0, str(HERE.parent / "constrained"))
    from predict import inputs, SUITES, isolated
    isolated()
    for suite in SUITES:
        for i, frames, _, _ in inputs(suite):
            room()
            f = frames[0]
            q = np.ascontiguousarray(f["disp_q"])
            c = f["conf"] & wire.CONF_LIVE
            gray = (f["left"] >> 4) * 17
            yield ("control" if i % 4 == 3 else "stop"), q, wire.reliable(q, c), gray
            del q, c, gray, f, frames
    isolated()


def exercise(views):
    room()
    packer, bank = codec.encoder(), bytearray(codec.COLOR)
    data = defaultdict(list)
    verified, host, child = False, 0, 0
    process = psutil.Process()
    with js() as peer:
        for i, (kind, q, mask, gray) in enumerate(views, 1):
            room()
            for a in (q, mask, gray):
                a.flags.writeable = False
            image = viewer._Image(i, i*648686, i*.024, q, mask, gray, False, False, True)
            for mono in (True, False) if kind != "analytic" else (i in (4, 5),):
                raw = viewer.encode(image, bank, gray=mono)
                begin = perf_counter()
                blob = packer(raw)
                elapsed = 1000*(perf_counter()-begin)
                peer.stdin.write(pack("<I", len(blob)))
                peer.stdin.write(blob)
                peer.stdin.flush()
                h, ms, tested, used = json.loads(peer.stdout.readline(384))
                verified |= tested
                check(h == sha256(raw).hexdigest(), "different_pixels")
                host = max(host, process.memory_info().rss)
                child = max(child, used)
                check(host + child < 255*2**20, "rss_cap")
                data[kind + ("_gray" if mono else "_color")].append(
                    [len(raw), len(blob), elapsed, ms])
                del raw, blob
            del image, q, mask, gray
    check(verified, "bad_frames_untested")
    print("sum_sampled_rss_mib", round((host+child)/2**20, 2))
    for key, values in sorted(data.items()):
        v = np.array(values)
        print(key, len(v), "packed", int((v[:,1] < v[:,0]).sum()),
              "bytes", tuple(int(n) for n in v[:, :2].sum(axis=0)),
              "p50,p95_encode_decode_ms", np.percentile(v[:,2:], [50,95], axis=0).round(3).tolist())
    if "analytic_color" in data:
        check(any(a == b for a, b, *_ in data["analytic_color"]), "missing_passthrough")
    else:
        check(all(len(data[k+"_"+m]) == n for k,n in (("stop",21),("control",7))
                  for m in ("gray","color")), "incomplete_suites")


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("--optical", action="store_true")
    exercise(optical() if p.parse_args().optical else synthetic())
