"""Independent NumPy packet source. Test data must be synthetic."""
import os
from pathlib import Path
import sys
from zlib import crc32
from struct import Struct
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / ".sim_out/v20/compact"
sys.path[:0] = [str(ROOT/"software/host_pc"), str(HERE.parent)]
from geometry_v11.v20 import wire as w

EXTRA = Struct(">IIIBBHI")
GROUP = 32 * 480
SIZE = 1260


def live(frame):
    q = frame["disp_q"].astype("<u2")
    if np.any((q >= 6144) & (q != 65535)):
        raise ValueError("illegal_code")
    q[q == 65535] = 6144
    c = frame["conf"].astype("<u2")
    words = q | ((c & 2) << 12) | ((c & 16) << 10) | ((c & 128) << 8)
    left = frame["left"].reshape(-1, 2)
    compact = np.empty((words.size // 2, 5), "u1")
    compact[:, :4] = words.view("u1").reshape(-1, 4)
    compact[:, 4] = (left[:, 0] >> 4) | (left[:, 1] & 240)
    return compact.tobytes()


def codewords(frame):
    words = np.empty((frame.size // 8, 21), "u1")
    words[:, 0:16:2] = frame["raw_left"].reshape(-1, 8)
    words[:, 1:16:2] = frame["raw_right"].reshape(-1, 8)
    c = frame["conf"].reshape(-1, 8)
    bits = ((c[..., None] >> np.array([0, 2, 3, 5, 6], "u1")) & 1)
    words[:, 16:] = np.packbits(bits.reshape(-1, 40), axis=1, bitorder="little")
    return words.reshape(-1, 32, SIZE)


def generate(frame, *, profile, seq, tick, dt, ll, lr, grid, burst, slot, age):
    if frame.dtype != w.DTYPE or frame.shape[1] != 1280 or frame.size % GROUP or not 0 <= slot < 8:
        raise ValueError("geometry")
    data = codewords(frame)
    count = len(data) * 33
    parity = np.bitwise_xor.reduce(data, axis=1)
    q, c = frame["disp_q"], frame["conf"]
    invalid = int(np.sum((q == 65535) | (q == 0)))
    excluded = int(np.sum(~((q > 0) & (q < 6144) & ((c & 18) == 2))))
    entire = (crc32(frame.tobytes()), invalid, excluded, age)
    compact_crc = crc32(live(frame))
    for i in range(count):
        group, code = divmod(i, 33)
        terminal = i >= count - 2
        flags = 2 | (int(profile.swap) << 2) | (8 if code == 32 else 0) | int(terminal)
        head = w.HEAD.pack(b"OHX1", seq, i, count, 1280, frame.shape[0], profile.calib_id,
                           profile.cfg_epoch, tick, profile.session_id, dt, ll, lr, flags,
                           6, 21, 1, *(entire if terminal else (0, 0, 0, 0)))
        extra = EXTRA.pack(grid, burst, (seq - slot) & w.MASK32, slot, 8, 0,
                           compact_crc if terminal else 0)
        body = parity[group] if code == 32 else data[group, code]
        before = head + extra + body.tobytes()
        yield before + w.CRC.pack(crc32(before))
