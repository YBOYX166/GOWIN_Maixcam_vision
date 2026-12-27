"""Corner-only, native OSH4 720p calibration records. No device access."""
from dataclasses import asdict, dataclass
from functools import lru_cache
from hashlib import sha256
import json
import math
from zlib import crc32

import cv2
import numpy as np

from .. import wire

W, H = wire.WIDTH, wire.HEIGHT
SIZE = W, H
BOARD = 9, 6
EXPOSURES = 8
SLOTS = 20
# Slots 5,10,15,20 are fixed before fitting. The same calibration grid
# must be latched for every shot, with a new ID per operator request.
HELD = (5, 10, 15, 20)
# Camera modes 0/1/2 from verification/v20_verify/core/sensor.py. All
# three have VTS=750 and use a common 27 MHz timestamp clock. Raw mode
# 0 replays at a different cadence from the compact metric stream.
PERIODS = (886875., 811716.1016949152, 648686.4406779661)
XY = np.mgrid[:9, :6].T.reshape(-1, 2).astype(float)
VERSION = "PG200-OSH4-720p-raw-9x6-dot-v1"


def need(good, reason):
    if not good:
        raise ValueError(reason)


def json_bytes(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")


@dataclass(frozen=True)
class Card:
    width_mm: float
    height_mm: float

    def __post_init__(self):
        need(all(type(k) in (int, float) and math.isfinite(k)
                 for k in (self.width_mm, self.height_mm)), "card_size")
        sx, sy = self.width_mm / 10., self.height_mm / 7.
        need(12. <= min(sx, sy) <= max(sx, sy) <= 35. and abs(sx / sy - 1.) <= .005,
             "card_scale_or_anisotropy")

    def object(self):
        return np.c_[XY * [self.width_mm / 10., self.height_mm / 7.],
                     np.zeros(len(XY))].astype("f")


@dataclass(frozen=True)
class PoseCorners:
    """No sensor image, file reference, operator name or box dimensions."""
    epoch: int
    session: int
    swap: bool
    peer: tuple
    seq: tuple
    ticks: tuple
    phases: tuple
    line_l: tuple
    line_r: tuple
    checks: tuple
    eyes: tuple
    jitter_p95: float
    grid: tuple

    @property
    def points(self):
        return np.asarray(self.grid, dtype=float)

    @property
    def sensor_mode(self):
        periods = np.array([wire.forward(a, b, wire.MASK64)
                            for a, b in zip(self.ticks, self.ticks[1:])])
        error = abs(periods[:, None] / PERIODS - 1.).max(0)
        need(error.min() <= .006, "raw_cadence")
        return int(np.argmin(error))

    def validate(self):
        need(type(self.peer) is tuple and self.epoch == 1, "raw_only_epoch")
        wire.RawProfile(0, self.epoch, self.session, self.swap, self.peer)
        for field, lo, hi in ((self.seq, 0, wire.MASK32), (self.ticks, 0, wire.MASK64),
                              (self.phases, -65535, 65535), (self.line_l, 16, 65535),
                              (self.line_r, 16, 65535), (self.checks, 0, wire.MASK32)):
            need(len(field) == EXPOSURES and all(type(x) is int and lo <= x <= hi
                 for x in field), "burst_metadata")
        period = PERIODS[self.sensor_mode]
        for i in range(EXPOSURES):
            a, b = self.line_l[i], self.line_r[i]
            need(abs(a - b) <= 4 and abs(self.phases[i]) <= min(a, b), "skew")
            need(abs((a+b)*375./period - 1.) <= .006, "line_cadence")
            if i:
                gap = wire.forward(self.ticks[i-1], self.ticks[i], wire.MASK64)
                need(wire.forward(self.seq[i-1], self.seq[i]) == 1 and
                     abs(gap - (a+b)*375) <= 2250 + 2*max(a, b), "raw_cadence")
        need(len(set(self.checks)) == EXPOSURES and len(self.eyes) == 16 and
             len(set(self.eyes)) == 16 and all(type(s) is str and len(s) == 64 and
             all(c in "0123456789abcdef" for c in s) for s in self.eyes), "replayed_eye")
        need(0. <= self.jitter_p95 <= .45, "moving_target")
        pts = self.points
        need(pts.shape == (2, 54, 2) and np.isfinite(pts).all(), "corner_shape")
        for p in pts:
            canonical(p, allow_reverse=False)
        dx, dy = (pts[0] - pts[1]).T
        need(np.median(dx) > 2. and np.median(abs(dy)) < 32. and np.ptp(dx) < 65.,
             "eye_order_or_correspondence")


def canonical(points, *, allow_reverse=True):
    grid = np.asarray(points, dtype=float).reshape(6, 9, 2)
    if allow_reverse and grid[0, -1, 0] < grid[0, 0, 0]:
        grid = grid[::-1, ::-1]
    step = np.diff(grid, axis=1), np.diff(grid, axis=0)
    need(all((s[..., k] > 7.).all() and (np.linalg.norm(s, axis=-1) >= 12.).all()
             for k, s in enumerate(step)), "landscape_pitch")
    corners = np.ascontiguousarray(grid.reshape(-1, 2))
    need(np.all((corners >= 8.) & (corners < [W-8, H-8])), "clipped_grid")
    return corners


@lru_cache(maxsize=1)
def _filters():
    signal = np.zeros((1, 25), "f")
    signal[0, 12] = 1.
    return [cv2.resize(signal, (50, 1), interpolation=f).reshape(25, 2)[8:17]
            for f in (cv2.INTER_NEAREST, cv2.INTER_LINEAR, cv2.INTER_CUBIC, cv2.INTER_LANCZOS4)]


def reject_vga_resize(image):
    """A 2x interpolation leaves a linear dependence between even/odd columns.

    This detects common resizers before trusting corner locations. A mode
    certificate remains mandatory because pixels cannot prove provenance.
    """
    rows = image[::11].astype(np.float32)
    even, odd = rows[:, ::2], rows[:, 1::2]
    for f in _filters():
        # Cross-convolve the two polyphase branches. Each originates from
        # the same unknown VGA row, so the two convolutions must then agree.
        a = cv2.filter2D(even, -1, f[::-1, 1][None])
        b = cv2.filter2D(odd, -1, f[::-1, 0][None])
        if np.sqrt(np.mean((a[:, 6:-6] - b[:, 6:-6]) ** 2)) < .58:
            raise ValueError("resampled_or_unverifiable_native")


def _marker(image, points):
    """Use the asymmetric dot above the top left black square.

    A plain 10x7 board is symmetric under a vertical flip. Corner ordering
    alone cannot disprove that error, even at perfect reprojection RMS.
    """
    grid = points.reshape(6, 9, 2)
    # A local homography keeps radial distortion away from the fiducial.
    checks = []
    for iy, rows in enumerate((slice(0, 3), slice(3, 6))):
        for ix, cols in enumerate((slice(0, 3), slice(6, 9))):
            subset = grid[rows, cols].reshape(-1, 2)
            board = XY.reshape(6, 9, 2)[rows, cols].reshape(-1, 2)
            h, _ = cv2.findHomography(board, subset, 0)
            need(h is not None, "marker_mapping")
            x, y = (8.5 if ix else -.5), (6.46 if iy else -1.46)
            center = np.asarray([x, y])
            offsets = np.array([[0., 0.], [.055, 0.], [-.055, 0.], [0., .055], [0., -.055]])
            samples = np.vstack([center + offsets, center + [.31, 0.] + offsets,
                                 center - [.31, 0.] + offsets])
            xy = cv2.perspectiveTransform(samples[None], h)[0]
            need(np.all((xy >= 3.) & (xy < [W-4, H-4])), "marker_cropped")
            grey = cv2.remap(image, xy.astype("f").reshape(-1, 1, 2), None,
                             cv2.INTER_LINEAR).reshape(3, 5)
            center, flank_a, flank_b = np.median(grey, axis=1)
            checks.append(min(flank_a, flank_b) - center)
    need(checks[0] >= 45. and max(checks[1:]) < 30., "missing_or_mirrored_marker")
    centers = (grid[:-1, :-1] + grid[1:, :-1] + grid[:-1, 1:] + grid[1:, 1:]) / 4.
    grey = cv2.remap(image, centers.astype("f"), None, cv2.INTER_LINEAR).astype(float)
    polarity = np.indices(grey.shape).sum(0) % 2
    need(np.percentile(grey[polarity == 1], 10) - np.percentile(grey[polarity == 0], 90)
         >= 45., "checker_phase_or_contrast")


def _detect(image, seed):
    grey = np.ascontiguousarray(image)
    if seed is None:
        reject_vga_resize(grey)
        ok, pts = cv2.findChessboardCornersSB(grey, BOARD, flags=cv2.CALIB_CB_NORMALIZE_IMAGE)
        need(ok and pts is not None, "no_complete_9x6")
        seed = canonical(pts)
    # Refine every view on its native samples, including the six inner
    # frames. First and last use completely separate board detections.
    p = np.array(seed, dtype="f", copy=True).reshape(-1, 1, 2)
    cv2.cornerSubPix(grey, p, (5, 5), (-1, -1), (cv2.TERM_CRITERIA_EPS |
                    cv2.TERM_CRITERIA_MAX_ITER, 25, .005))
    result = canonical(p, allow_reverse=False)
    _marker(grey, result)
    return result


def _sensor(pair):
    eyes = (pair.raw_left, pair.raw_right)
    backing = []
    for image in eyes:
        need(type(image) is np.ndarray and image.shape == (H, W) and image.dtype == np.uint8
             and not image.flags.writeable and image.strides == (W * 7, 7), "native_raw_layout")
        root = image
        while type(root) is np.ndarray:
            need(not root.flags.writeable, "mutable_raw")
            root = root.base
        need(type(root) is bytes and len(root) == W * H * 7, "non_native_storage")
        backing.append(root)
    need(backing[0] is backing[1] and crc32(backing[0]) == pair.crc, "raw_frame_crc")
    pixels = np.frombuffer(backing[0], wire.DTYPE)
    need(all(image.ctypes.data == pixels.ctypes.data + i for i, image in enumerate(eyes))
         and not pixels["left"].any() and not pixels["right"].any()
         and np.all(pixels["disp_q"] == 65535) and not pixels["conf"].any(), "raw_fields")
    return eyes


def consume_raw(pairs, binding):
    """Consume a *single* independently requested burst. Retain corners only."""
    need(type(binding) is wire.RawProfile and binding.cfg_epoch == 1 and
         len(pairs) == EXPOSURES, "eight_raw_pairs")
    stamps, hashes = [], []
    for i, frame in enumerate(pairs):
        need(type(frame) is wire.RawPair and frame.profile == binding and
             frame.segment == pairs[0].segment, "session_or_segment")
        need(math.isfinite(frame.first_s) and math.isfinite(frame.complete_s) and
             0. <= frame.complete_s - frame.first_s <= 1. and
             (not i or frame.first_s >= pairs[i-1].complete_s), "transport_sequence")
        hashes.extend(sha256(im.tobytes()).hexdigest() for im in _sensor(frame))
        stamps.append((frame.seq, frame.tick, frame.dt, frame.line_l, frame.line_r, frame.crc))
    need(len(set(hashes)) == len(hashes), "replayed_eye")
    rows = []
    for i, item in enumerate(pairs):
        seed = (None, None) if i in (0, EXPOSURES-1) else rows[0]
        rows.append(np.stack([_detect(item.raw_left, seed[0]), _detect(item.raw_right, seed[1])]))
    points = np.asarray(rows)
    center = np.median(points, axis=0)
    motion = np.linalg.norm(points - center, axis=-1)
    need(motion.max() <= 1.15, "unsteady_corner")
    coords = tuple(tuple(tuple(xy) for xy in eye) for eye in center.tolist())
    row = PoseCorners(binding.cfg_epoch, binding.session_id, binding.swap, binding.peer,
                      *zip(*stamps), tuple(hashes), float(np.percentile(motion, 95)), coords)
    row.validate()
    return row


def unique(old, row):
    row.validate()
    for prior in old:
        need((row.epoch, row.swap, row.peer, row.sensor_mode) ==
             (prior.epoch, prior.swap, prior.peer, prior.sensor_mode),
             "mixed_rig")
        need(row.session != prior.session and set(row.eyes).isdisjoint(prior.eyes),
             "reused_observation")
        drift = np.linalg.norm(row.points - prior.points, axis=2)
        need(np.median(drift) >= 10., "repeat_pose")


def encode(row, card, run, position, *, simulated):
    need(type(simulated) is bool and 1 <= position <= SLOTS, "record_type")
    row.validate()
    data = dict(schema=VERSION, size=SIZE, mode="RAW_ONLY", card=asdict(card), run=run,
                simulated=simulated, position=position, held=position in HELD, pose=asdict(row))
    return json_bytes(dict(data=data, sha256=sha256(json_bytes(data)).hexdigest()))


def decode(body, card, run, position, *, simulated):
    doc = json.loads(body)
    raw = doc["data"]["pose"]
    def freeze(v):
        return tuple(freeze(x) for x in v) if type(v) is list else v
    row = PoseCorners(**{k: freeze(v) for k, v in raw.items()})
    need(encode(row, card, run, position, simulated=simulated) == body, "invalid_observation_seal")
    return row
