"""Pinhole test source. Never use for a hardware receipt or accuracy claim.

The left Q6 is a noisy, quantised *projection*; it did not come from a
stereo matcher. The right view is projected independently, including the
baseline, principal point and face occlusions. No filenames, object poses
or truth values are passed to the observers.
"""
from copy import copy
from dataclasses import replace
from pathlib import Path
import sys
from zlib import crc32

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "turn_witness"))
from laboratory import H, W, cv2, np, Rig, wire
from geometry_v11.v20.trackproof.contract import PERIOD

PROFILE = wire.Profile(0x06000001, 3, 10, False, ("127.0.0.1", 6160))
STEP = PERIOD / 27e6
NATIVE = (H, W)
EXPAND = (np.arange(256, dtype="u1") >> 4)*17


def sequence(angles, mode, *, overlap=False, hold=False):
    """Fixed before looking at output. Smooth rotations with no position labels."""
    a, b, c = angles
    yield from [(None, 0)] * 18
    for i, yaw in enumerate((a, b, c)):
        other = int(mode == "swap" and i > 0)
        stop = 92 if overlap else 162
        for j in range((stop, stop, 300 if hold else 198)[i]):
            if mode == "lost" and i == 1 and j == 80:
                yield None, 0
            else:
                yield yaw, other
        if i < 2:
            for j in range(1, 31):
                t = j / 31.
                yield yaw + (angles[i+1]-yaw)*t*t*(3-2*t), other
    yield from [(None, 0)] * 14


def live_bytes(q, flags, left):
    """Straight LIVE field packing. The controller checks the inverse separately."""
    raw = np.empty((left.shape[0], left.shape[1]//2), wire.PAIR)
    joined = q.copy()
    joined[joined == 65535] = 6144
    # The fixture emits exactly two kinds of confidence codes.
    joined |= np.where(flags == 0x82, np.uint16(0xa000), np.uint16(0x4000))
    raw['words'] = joined.reshape(raw.shape + (2,))
    raw['display'] = (left[:, ::2] >> 4) | (left[:, 1::2] & 0xf0)
    return raw


class Projector:
    def __init__(self, seed):
        self.left = a = Rig(seed)
        self.right = b = copy(a)
        self.cam = dict(a.cam)
        b.center = a.center - [a.cam["d_cx"], 0.]
        b.origin = a.origin - a.x*a.cam["baseline_mm"]
        # The floor and far plane are stationary. Map their texture at
        # the correct disparity instead of reusing a zero-shift background.
        x = np.arange(W, dtype="f")[None, :] + a.floor[:, :1].astype("f") / 64
        y = np.broadcast_to(np.arange(H, dtype="f")[:, None], NATIVE)
        b.white = cv2.remap(a.white, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        self.prev = self.cache = self.packed = self.second = None
        self.right_placement = None
        self.rng = np.random.default_rng(1809+seed)
        self.prepared = None

    def templates(self, placements):
        """Benchmark input only. Render clean pinhole patches before timing.

        No full exposures, noisy samples, right images, timing or requests
        are known to the receiver. Changing pose cannot leak pixels from
        the previous patch into the static background.
        """
        if self.prev is not None or self.prepared is not None:
            raise ValueError("already_rendering")
        self.background = live_bytes(self.left.floor,self.left.trusted,self.left.white)
        total = self.background.nbytes
        prepared = {}
        for k in dict.fromkeys(placements):
            mono,q,conf,bounds = self.left.project(k[0],other=k[1])
            if conf is not self.left.trusted:
                raise ValueError("varying_trust")
            x,y,r,b = bounds
            value = mono[y:b,x:r].copy(),q[y:b,x:r].copy(),bounds
            total += value[0].nbytes+value[1].nbytes
            if total > 40*2**20:
                raise ValueError("source_cache_limit")
            prepared[k] = value
        self.prepared = prepared
        return total

    def capture(self, seq, placement, history, *, worker=None, segment=0):
        if self.prepared is not None:
            mono,base,(x,y,r,b) = self.prepared[placement]
            left,q,flags = self.left.white.copy(),self.left.floor.copy(),self.left.trusted.copy()
            if self.prev != placement:
                self.packed = self.background.copy()
                self.prev = placement
        else:
            left,q,flags,(x,y,r,b) = self._base(placement)
            mono = left[y:b,x:r]
            base = q[y:b,x:r]
        area = np.s_[y:b, x:r]
        def noise(n):
            return self.rng.integers(-n, n+1, (b-y, r-x), dtype="i2")
        left[area] = np.clip(mono+noise(4), 0, 255)
        q[area] = base + noise(9)
        toss = noise(20)
        flags[area][toss > 15] = 0x10
        q[area][toss < -18] = 65535
        # Input to the software session starts at decoded planes. Keep a
        # genuine packed CRC of the entire image even outside the noisy crop.
        near, far = x & ~1, (r+1) & ~1
        crop = np.s_[y:b, near:far]
        self.packed[y:b, near//2:far//2] = live_bytes(q[crop], flags[crop], left[crop])
        arrays = q, flags, wire.reliable(q, flags), cv2.LUT(left, EXPAND)
        for field in arrays:
            field.flags.writeable = False
        invalid = int(np.count_nonzero(q == 65535))
        excluded = wire.COUNT - int(np.count_nonzero(arrays[2]))
        frame = wire.Frame(PROFILE, seq, round(seq * PERIOD), 0, 865, 865,
                           crc32(self.packed), invalid, excluded, 550123, 0., 0., segment, *arrays, None)
        if not history:
            return frame, None
        left.flags.writeable = False
        if worker is not None:
            return frame, worker.submit(self.history, frame, placement, left)
        return frame, self.history(frame, placement, left)

    def _base(self, placement):
        if self.prev != placement:
            self.cache = self.left.project(placement[0], other=placement[1])
            self.packed = live_bytes(self.cache[1], self.cache[2], self.cache[0])
            self.prev = placement
        gray,base,quality,box = self.cache
        return gray.copy(),base.copy(),quality.copy(),box

    def history(self, frame, placement, left):
        # Only one serialized producer ever touches the right projection.
        # It sees the exact immutable exposure requested, never a newer LIVE.
        seq = frame.seq
        yaw, other = placement
        if self.right_placement != placement:
            self.second = self.right.project(yaw, other=other)
            self.right_placement = placement
        right, _, _, (x, y, r, b) = self.second
        area = np.s_[y:b, x:r]
        eye = right.copy()
        # A separate stream of sensor noise cannot change future LIVE frames.
        stream = np.random.default_rng(290008+seq)
        eye[area] = np.clip(right[area]+stream.integers(-4, 5, (b-y, r-x), dtype="i2"), 0, 255)
        field = np.empty(NATIVE, wire.DTYPE)
        # Ideal pinholes with identity rectification.
        field["raw_left"] = field["left"] = left
        field["raw_right"] = field["right"] = eye
        field["disp_q"], field["conf"] = frame.q, frame.conf
        immutable = field.tobytes()
        q, c, t, l, f = wire.unpack(immutable, True)
        return replace(frame, crc=crc32(immutable), q=q, conf=c, trusted=t, preview=l, pixels=f)
