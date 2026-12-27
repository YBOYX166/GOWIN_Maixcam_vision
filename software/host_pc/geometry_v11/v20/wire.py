"""OSH4 receiver for the native 1280×720 D96 stream.

Applications supply a binding, never learned from an incoming image.
LIVE carries Q6, three confidence flags and a display-only 4-bit luma.
Only STILL carries raw and rectified binocular images and the full
confidence byte. CRC32 detects errors, it does not authenticate a sender.
"""
from collections import Counter
from dataclasses import dataclass
from ipaddress import IPv4Address
import math
from struct import Struct
from time import perf_counter
from zlib import crc32

import numpy as np
from udp_contest_v9 import DTYPE, SOURCE, reliable

HEAD = Struct(">4sIHHHHIIQIiHHBBBBIIII")
CRC = Struct(">I")
WIDTH, HEIGHT = 1280, 720
COUNT, PAYLOAD, LENGTH = WIDTH * HEIGHT, 1280, 1348
LIVE, STILL = 1800, 5040
CONF_LIVE = 0x92
MASK32, MASK64 = (1 << 32) - 1, (1 << 64) - 1
PAIR = np.dtype([("words", "<u2", 2), ("display", "u1")])
assert HEAD.size + PAYLOAD + CRC.size == LENGTH
assert LIVE * PAYLOAD == COUNT * 5 // 2 and STILL * PAYLOAD == COUNT * DTYPE.itemsize


def forward(a, b, mask=MASK32):
    d = (b - a) & mask
    return d if 0 < d <= mask // 2 else 0


@dataclass(frozen=True)
class Profile:
    calib_id: int
    cfg_epoch: int
    session_id: int
    swap: bool
    peer: tuple = SOURCE

    def __post_init__(self):
        raw = type(self) is RawProfile
        if (type(self.calib_id) is not int or
                not (self.calib_id == 0 if raw else 0 < self.calib_id <= MASK32)
                or not all(type(v) is int and 0 < v <= MASK32 for v in (self.cfg_epoch, self.session_id))
                or type(self.swap) is not bool or type(self.peer) is not tuple
                or len(self.peer) != 2 or str(IPv4Address(self.peer[0])) != self.peer[0]
                or type(self.peer[1]) is not int or not 0 < self.peer[1] < 65536):
            raise ValueError("binding")


@dataclass(frozen=True)
class RawProfile(Profile):
    """Explicit uncalibrated acquisition. Cannot output a Frame."""


@dataclass(frozen=True, eq=False)
class RawPair:
    profile: RawProfile
    seq: int
    tick: int
    dt: int
    line_l: int
    line_r: int
    crc: int
    first_s: float
    complete_s: float
    segment: int
    raw_left: np.ndarray
    raw_right: np.ndarray


@dataclass(frozen=True, eq=False)
class Frame:
    profile: Profile
    seq: int
    tick: int
    dt: int
    line_l: int
    line_r: int
    crc: int
    invalid: int
    excluded: int
    commit_ticks: int
    first_s: float
    complete_s: float
    segment: int
    q: np.ndarray
    conf: np.ndarray
    trusted: np.ndarray
    preview: np.ndarray
    pixels: object  # None on LIVE, original read-only DTYPE plane on STILL

    @property
    def full(self):
        return self.pixels is not None

    @property
    def confidence_mask(self):
        return 255 if self.full else CONF_LIVE

    def follows(self, previous, *, period=None):
        if (previous is None or self.profile != previous.profile or self.segment != previous.segment
                or forward(previous.seq, self.seq) != 1 or previous.full != self.full):
            return False
        gap = forward(previous.tick, self.tick, MASK64)
        return gap > 0 and (period is None or period[0] <= gap <= period[1])


def unpack(payload, full):
    """Return q, masked/full confidence, trustworthy mask, preview, optional full data."""
    if full:
        pixels = np.frombuffer(payload, dtype=DTYPE).reshape(HEIGHT, WIDTH)
        q, conf = pixels["disp_q"], pixels["conf"]
        if np.any((q >= 6144) & (q != 65535)):
            raise ValueError("illegal_code")
        preview = pixels["left"]
    else:
        pixels = None
        pairs = np.frombuffer(payload, PAIR)
        words = pairs["words"].reshape(HEIGHT, WIDTH)
        q = words & 0x1fff
        if q.max() > 6144:
            raise ValueError("illegal_code")
        q[q == 6144] = 65535
        conf = _CONF[(words >> 8).astype("u1")]
        left = pairs["display"]
        preview = np.empty((HEIGHT, WIDTH), np.uint8)
        out = preview.reshape(-1, 2)
        out[:, 0] = (left & 15) * 17
        out[:, 1] = (left >> 4) * 17
    trusted = reliable(q, conf)
    for array in (q, conf, trusted, preview, pixels):
        if array is not None:
            array.flags.writeable = False
    return q, conf, trusted, preview, pixels


_CONF = np.array([((i >> 4) & 2) | ((i >> 2) & 16) | (i & 128) for i in range(256)], dtype="u1")
_CONF.flags.writeable = False


class Decoder:
    """Single-frame reassembly. Accept packet reordering inside that frame.

    The newest sequence fences earlier data even after cancellation. Missing
    sequences, timeouts or failed active certificates end a continuity segment.
    """
    def __init__(self, binding, *, timeout=.16):
        if not isinstance(binding, Profile) or not 0.01 <= timeout <= 1.:
            raise ValueError("profile")
        self.binding, self.timeout = binding, timeout
        self.fixed = (WIDTH, HEIGHT, binding.calib_id, binding.cfg_epoch)
        self.raw_only = type(binding) is RawProfile
        self.flags = int(binding.swap) * 4 + int(self.raw_only) * 8
        self.counts = Counter()
        self.high = self.active = self.last_tick = None
        self.last_time = -math.inf
        self.segment = 0
        self.data = self.seen = self.tail = None

    def _abort(self, reason):
        self.counts[reason] += 1
        if self.active is not None:
            self.counts["aborted"] += 1
            self.active = self.data = self.seen = self.tail = None
            self.segment += 1

    def expire(self, now):
        if not math.isfinite(now) or now < self.last_time:
            self._abort("receiver_clock")
            return False
        # A timeout poll can run between an IOCP timestamp and the native
        # ring publishing that packet. Only packets advance the order fence.
        if self.active is not None and now - self.start > self.timeout:
            self._abort("timeout")
        return True

    def _start(self, seq, count, stamp, now):
        if self.high is not None:
            gap = forward(self.high, seq)
            if not gap:
                self.counts["late"] += 1
                return False
            if self.active is not None:
                self._abort("incomplete")
            if gap > 1:
                self.counts["missing"] += gap - 1
                self.segment += 1
        self.high = self.active = seq
        if self.last_tick is not None and not forward(self.last_tick, stamp[0], MASK64):
            self._abort("stale_exposure")
            return False
        self.start, self.stamp, self.left = now, stamp, count
        self.data = bytearray(count * PAYLOAD)
        self.seen = bytearray(count)
        self.next_index = 0
        self.tail = None
        return True

    def push(self, packet, addr, now=None):
        if now is None:
            now = perf_counter()
        if not self.expire(now):
            return
        self.last_time = now
        if addr != self.binding.peer:
            self.counts["foreign"] += 1
            return
        if len(packet) != LENGTH:
            self._abort("length")
            return
        view = memoryview(packet)
        if crc32(view[:-4]) != CRC.unpack_from(view, LENGTH - 4)[0]:
            self._abort("packet_crc")
            return
        (tag, seq, i, count, w, h, cal, epoch, tick, session, dt, ll, lr, flags, frac,
         bits, version, check, invalid, excluded, commit) = HEAD.unpack_from(view)
        full = bool(flags & 2)
        terminal = i + 1 == count
        if (tag != b"OSH4" or (w, h, cal, epoch) != self.fixed or session != self.binding.session_id
                or count != (STILL if full else LIVE) or i >= count
                or self.raw_only and not full
                or flags != self.flags + 2 * full + terminal or (frac, bits, version) !=
                (6, 56 if full else 20, 1)):
            self._abort("header")
            return
        stamp = tick, dt, ll, lr, full
        if self.active != seq and not self._start(seq, count, stamp, now):
            return
        if stamp != self.stamp or min(ll, lr) < 16 or abs(ll-lr) > 4 or abs(dt) > min(ll, lr):
            self._abort("phase_or_stamp")
            return
        tail = check, invalid, excluded, commit
        if not terminal and any(tail) or terminal and (not commit or not invalid <= excluded <= COUNT):
            self._abort("certificate")
            return
        source = view[HEAD.size:-4]
        start = i * PAYLOAD
        if self.seen[i]:
            if self.data[start:start+PAYLOAD] != source or terminal and self.tail != tail:
                self._abort("conflict")
            else:
                self.counts["duplicate"] += 1
            return
        if terminal:
            self.tail = tail
        else:
            self.expected = bytes(view[:HEAD.size])
            self.next_index = i+1
        self.seen[i] = 1
        self.data[start:start+PAYLOAD] = source
        self.left -= 1
        if not self.left:
            return self._finish(now)

    def _restore(self, full, invalid, excluded):
        arrays = unpack(bytes(self.data), full)
        q, _, trusted, _, _ = arrays
        if (COUNT - np.count_nonzero((q > 0) & (q < 6144)) != invalid
                or COUNT - np.count_nonzero(trusted) != excluded):
            raise ValueError("point_count")
        return arrays

    def _finish(self, now):
        tick, dt, ll, lr, full = self.stamp
        check, invalid, excluded, commit = self.tail
        if crc32(self.data) != check:
            self._abort("frame_crc")
            return
        try:
            arrays = self._restore(full, invalid, excluded)
        except ValueError as exc:
            self._abort(str(exc))
            return
        if self.raw_only:
            pixels = arrays[-1]
            if (invalid != COUNT or excluded != COUNT or np.any(pixels["left"])
                    or np.any(pixels["right"]) or np.any(pixels["disp_q"] != 65535)
                    or np.any(pixels["conf"])):
                self._abort("raw_only_fields")
                return
            frame = RawPair(self.binding, self.active, tick, dt, ll, lr, check,
                            self.start, now, self.segment, pixels["raw_left"], pixels["raw_right"])
        else:
            frame = Frame(self.binding, self.active, tick, dt, ll, lr, check, invalid, excluded,
                          commit, self.start, now, self.segment, *arrays)
        self.last_tick = tick
        self.active = self.data = self.seen = self.tail = None
        self.counts["raw" if self.raw_only else "still" if full else "live"] += 1
        return frame
