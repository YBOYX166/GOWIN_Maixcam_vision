"""Bit reconstruction for the opt-in OHX1 history experiment.

The FPGA supplies Q6, confidence and BOTH raw 8-bit images. This decoder
never runs a matcher or infers a missing exposure. No I/O in this module.
"""
from dataclasses import replace
from hashlib import sha256
from struct import Struct
from time import perf_counter
from zlib import crc32

import cv2
import numpy as np

from .. import wire as w
from ..calibration import warp

EXTRA = Struct(">IIIBBHI")
PREFIX = w.HEAD.size + EXTRA.size
BODY = w.LENGTH - PREFIX - w.CRC.size
STRIPES, K, N, TOTAL = 60, 32, 33, 1980
assert BODY == 1260 and BODY*K*STRIPES*8 == 21*w.COUNT and TOTAL == N*STRIPES


class Maps:
    """Pin hardware-order absolute Q4 maps to the reviewed bytes exactly."""
    def __init__(self, grid, expected_sha):
        if type(grid) is not bytes or sha256(grid).hexdigest() != expected_sha:
            raise ValueError("grid_sha256")
        self.grid_crc = crc32(grid)
        xy = warp.expand(grid)
        self.tables = tuple(self._table(xy[:, :, e, :]) for e in (0, 1))

    @staticmethod
    def _table(xy):
        # OpenCV's fixed map uses five fractional bits per axis, so Q4
        # coordinates always index an even-phase entry. At the last source
        # row/column RTL rejects the whole 2x2 footprint even at phase zero.
        integer = np.ascontiguousarray(xy >> 4, dtype=np.int16)
        x, y = integer.transpose(2, 0, 1)
        outside = (x < 0) | (x >= w.WIDTH-1) | (y < 0) | (y >= w.HEIGHT-1)
        fraction = (((xy[:, :, 1] & 15) << 6) | ((xy[:, :, 0] & 15) << 1)).astype("u2")
        integer[outside] = -2
        integer.flags.writeable = fraction.flags.writeable = False
        return integer, fraction

    def render(self, eye, raw):
        return cv2.remap(raw, *self.tables[eye], interpolation=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def repair(data, seen):
    """Complete at most one missing codeword per stripe, including parity.

    Reconstructed packets stay in the same buffer. Any later original must
    be identical, even when the numerical decoder is already running.
    """
    if len(data) != TOTAL*BODY or len(seen) != TOTAL:
        raise ValueError("stripe_layout")
    lost = ~np.frombuffer(seen, "u1").reshape(STRIPES, N).astype(bool)
    if (lost.sum(1) > 1).any():
        raise ValueError("multiple_losses")
    blocks = np.frombuffer(data, "u1").reshape(STRIPES, N, BODY)
    sums = np.bitwise_xor.reduce(blocks, axis=1)
    rows, columns = np.nonzero(lost)
    if np.any(sums[~lost.any(1)]):
        raise ValueError("inconsistent_parity")
    blocks[rows, columns, :] = sums[rows]
    return int(np.count_nonzero(columns != K))


def restore(maps, data, live, first_s, last_s, still_crc):
    """Private worker. The caller must validate the LIVE stamp and certificate."""
    t = perf_counter()
    # A parity word is present after every 32 data words; keep it out of
    # the seven-byte logical image, including all subsequent row boundaries.
    src = np.frombuffer(data, "u1").reshape(STRIPES, N, BODY)
    words = np.ascontiguousarray(src[:, :K]).reshape(-1, 21)
    out = np.empty((w.HEIGHT, w.WIDTH), w.DTYPE)
    out["raw_left"] = words[:, :16:2].reshape(out.shape)
    out["raw_right"] = words[:, 1:16:2].reshape(out.shape)
    out["left"] = maps.render(0, out["raw_left"])
    out["right"] = maps.render(1, out["raw_right"])
    out["disp_q"] = live.q
    # Pack groups of eight samples as 40 bits, low 5-bit field first.
    packed = np.zeros(len(words), dtype="<u8")
    packed.view("u1").reshape(-1, 8)[:, :5] = words[:, 16:]
    conf = np.empty((len(words), 8), "u1")
    for i in range(8):
        f = (packed >> (i*5)).astype("u1") & 31
        conf[:, i] = (f & 1) | ((f & 6) << 1) | ((f & 24) << 2)
    out["conf"] = conf.reshape(out.shape) | (live.conf & w.CONF_LIVE)
    payload = out.tobytes()
    if crc32(payload) != still_crc:
        raise ValueError("full_frame_crc")
    q, c, keep, preview, pixels = w.unpack(payload, True)
    if ((w.COUNT - np.count_nonzero((q > 0) & (q < 6144))) != live.invalid or
            (w.COUNT - np.count_nonzero(keep)) != live.excluded or
            not np.array_equal(keep, live.trusted) or
            not np.array_equal(((preview >> 4)*17), live.preview)):
        raise ValueError("live_counts_or_high_luma")
    frame = replace(live, crc=still_crc, first_s=first_s, complete_s=last_s,
                    q=q, conf=c, trusted=keep, preview=preview, pixels=pixels)
    return frame, 1000*(perf_counter()-t)
