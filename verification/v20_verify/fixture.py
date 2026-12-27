"""Deterministic test transmitter. Does not bind a port or impersonate a board."""
from pathlib import Path
import sys
from zlib import crc32

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "software/host_pc"))
from geometry_v11.v20 import wire as w

TEST = w.Profile(0x10203040, 20, 0x11223344, False, ("192.0.2.1", 52010))
TICKS = 648000


def pattern(seed=0):
    f = np.empty((w.HEIGHT, w.WIDTH), w.DTYPE)
    i = np.arange(w.COUNT, dtype=np.uint32).reshape(f.shape)
    for j, name in enumerate(f.dtype.names):
        f[name] = (i * (13 + j*16) + (i >> (1 + j)) + seed + j*11) & 255
    f["disp_q"] = (i + seed) % 6144
    f["disp_q"].ravel()[1::4093] = 65535
    f.flags.writeable = False
    return f


def pack(frame, full):
    assert frame.dtype == w.DTYPE and frame.shape == (w.HEIGHT, w.WIDTH)
    q, c = frame["disp_q"].astype("<u2"), frame["conf"].astype("<u2")
    good = (q >= 1) & (q <= 6143)
    keep = good & ((c & 18) == 2)
    counts = int((~good).sum()), int((~keep).sum())
    if full:
        data = frame.tobytes()
    else:
        q[q == 65535] = 6144
        value = q | ((c & 2) << 12) | ((c & 16) << 10) | ((c & 128) << 8)
        gray = frame["left"].reshape(-1, 2)
        encoded = np.empty((w.COUNT // 2, 5), "u1")
        encoded[:, :4] = value.astype("<u2").view("u1").reshape(-1, 4)
        encoded[:, 4] = (gray[:, 0] >> 4) | (gray[:, 1] & 240)
        data = encoded.tobytes()
    return data, (crc32(data), *counts, 647333)


def crc(data):
    return bytes(data) + crc32(data).to_bytes(4, "big")


def packets(batch, seq=1, *, tick=None, profile=TEST, dt=-1):
    data, tail = batch
    n = len(data) // 1280
    if tick is None:
        tick = (seq * TICKS) & w.MASK64
    full = n == 5040
    assert len(data) == n * 1280 and n in (1800, 5040)
    for i in range(n):
        end = i == n - 1
        flags = ((profile.calib_id == 0) << 3) | (profile.swap << 2) | (full << 1) | end
        header = w.HEAD.pack(b"OSH4", seq, i, n, 1280, 720, profile.calib_id,
                             profile.cfg_epoch, tick, profile.session_id, dt, 864, 864,
                             flags, 6, 56 if full else 20, 1, *(tail if end else (0,) * 4))
        yield crc(header + data[i * 1280:(i + 1) * 1280])


def feed(dec, stream, start=1., peer=TEST.peer):
    return [f for k, p in enumerate(stream) if
            (f := dec.push(p, peer, start + k * .000012)) is not None]

def batches(stream, start=1., spacing=12.e-6, *, match=True):
    from geometry_v11.v20 import wire_native as fast
    n = 0
    for k, pkt in enumerate(stream):
        if n == 0:
            buf = fast.Buffer()
            view = memoryview(buf).cast("B")
        offset = n * fast.STRIDE
        fast.ABI.pack_into(view, offset, start + spacing*k, len(pkt), int(match))
        offset += fast.ABI.size
        view[offset:offset+len(pkt)] = pkt
        n += 1
        if n == fast.BATCH:
            yield buf, n
            n = 0
    if n:
        yield buf, n
