"""Causal shot selection. Only a request and a motion veto, never a measurement.

LIVE supplies Q6 for target evidence. A 4-bit image may *veto* motion but
can never supply depth, coordinates, metric edges or an object identity.
An 8+3 capture must still pass the independent native checks downstream.
"""

from dataclasses import dataclass
from collections import deque
import numpy as np
import cv2
from .. import wire, hd_probe
from . import coverage
from ..perimeter.scene import _floor
from ...panels import need

STEP = 8
WAIT = 9  # at 41.62 Hz covers ~192 ms from first to last stable observation
LEGAL = (np.arange(256) % 17 != 0).astype(np.uint8)
MASK = np.ones((3, 3), np.uint8)
S = np.s_[STEP // 2 :: STEP, STEP // 2 :: STEP]


@dataclass(frozen=True)
class Body:
    # Coordinates and pixel indices are on the decimated grid, never metric extents.
    box: tuple
    occupancy: np.ndarray
    q: np.ndarray
    preview: np.ndarray


class Surface:
    """Fit a common support in disparity space. Do not subtract an empty frame."""

    def __init__(self, cam):
        c = self.cam = hd_probe.camera(cam, require_hd=True)
        y, x = np.mgrid[STEP // 2 : c["height"] : STEP, STEP // 2 : c["width"] : STEP]
        self.u = x
        self.rays = np.stack([(x - c["cx"]) / c["fx"], (y - c["cy"]) / c["fy"], np.ones_like(x)], -1)
        self.level = None

    def candidates(self, q, conf):
        raw = q[S]
        d = raw.astype(np.float32) * (1.0 / 64) - self.cam["d_cx"]
        ok = wire.reliable(raw, conf[S]) & (d > 2.0) & (self.u - raw * (1.0 / 64) >= 5.0)
        if self.level is None:
            p, resid = _floor(self.rays[ok], d[ok].astype(float))
            self.level = (self.rays @ p).astype(np.float32)
            self.resid = resid
            self.slope = STEP * np.linalg.norm(p[:2]) / self.cam["fy"]
        vertical = d - self.level
        base = ok & (np.abs(vertical) < 0.38)
        support = base.reshape(5, 18, 8, 20).sum((1, 3))
        need(
            base.sum() >= max(240, 0.14 * ok.sum())
            and (support > 40).sum() >= 6
            and np.count_nonzero(np.any(support > 40, axis=0)) >= 4,
            "changed_support",
        )
        exposed = ok & (vertical > max(0.55, 6.0 * self.resid))
        # Grow only across adjacent compatible disparities. A distant wall
        # can be directly behind a box in the image while metres away in 3D.
        remaining = cv2.erode(exposed.view("u1"), MASK, borderType=cv2.BORDER_CONSTANT, borderValue=0)
        flood = np.pad((~exposed).view("u1"), 1, constant_values=1)
        gap = float(np.clip(self.slope + 4 * self.resid, 0.8, 1.6))
        flags = 8 | cv2.FLOODFILL_MASK_ONLY | (2 << 8)
        found = []
        count = 0
        while cv2.countNonZero(remaining):
            count += 1
            if count > 96:
                return None  # unbounded clutter must not stall the live stream
            x, y = cv2.minMaxLoc(remaining)[3]
            n, _, _, rect = cv2.floodFill(d, flood, (x, y), 0.0, gap, gap, flags)
            a, b, w, h = rect
            label = flood[b + 1 : b + 1 + h, a + 1 : a + 1 + w]
            member = label == 2
            remaining[b : b + h, a : a + w][member] = 0
            label[member] = 1
            if min(w, h) < 6 or n < max(48, 0.20 * w * h):
                continue
            full = np.zeros_like(exposed)
            full[b : b + h, a : a + w] = member
            # Reject a clipped surface and the near-horizon far wall.
            if (
                a < 2
                or b < 2
                # Invalid left-edge codes can erase every point at the actual
                # sensor boundary. Check the projected *right* pupil as well.
                or np.any(self.u[full] - raw[full] / 64.0 < 2 * STEP)
                or a + w > exposed.shape[1] - 2
                or b + h > exposed.shape[0] - 2
                or not np.any(full & (self.level > 2.0))
            ):
                continue
            found.append((n, rect, full))
        if not found:
            return None
        found.sort(key=lambda z: -z[0])
        if len(found) > 1 and found[0][0] < 2 * found[1][0]:
            return None
        _, box, member = found[0]
        return box, member, raw.copy()

    def locate(self, q, conf, preview):
        found = self.candidates(q, conf)
        if found is None:
            return None
        a, b, raw = found
        image = cv2.resize(preview, (640, 360), interpolation=cv2.INTER_AREA)
        return Body(a, b, raw, image)


@dataclass(frozen=True)
class Difference:
    iou: float
    samples: int
    disparity_px: float
    flow_px: float
    features: int

    @property
    def steady(self):
        return (
            self.samples >= 40
            and self.iou >= 0.61
            and self.disparity_px <= 0.21
            and self.features >= 7
            and self.flow_px <= 0.80
        )

    @property
    def distinct(self):
        return (
            self.iou < 0.47
            or (self.samples >= 40 and self.disparity_px > 0.55)
            or (self.features >= 7 and self.flow_px > 7.0)
        )


def opposed_depth(ref, new):
    """Change evidence only. A rotating box may have a stationary centre.

    Require opposite signed depth changes on two separated, well-covered
    vertical strips of the same foreground. No code from this comparison
    supplies model dimensions or declares that the new exposure is steady.
    """
    y, x = np.nonzero(ref.occupancy & new.occupancy)
    if len(x) < 80:
        return False
    width = int(x.max()-x.min())+1
    if width < 12:
        return False
    groups = ((x-x.min())*4)//width
    delta = ref.q[y, x].astype(np.int32) - new.q[y, x]
    shifts = {}
    for i in range(4):
        m = groups == i
        if (np.count_nonzero(m) >= 40 and len(np.unique(x[m])) >= 3
                and len(np.unique(y[m])) >= 5):
            value = float(np.median(delta[m]))/64.
            if abs(value) > 0.55:
                if any(abs(i-j) >= 2 and value*old < 0 for j, old in shifts.items()):
                    return True
                shifts[i] = value
    return False


def difference(ref, new, *, flow=True):
    shared = ref.occupancy & new.occupancy
    n = cv2.countNonZero(shared.view("u1"))
    union = cv2.countNonZero((ref.occupancy | new.occupancy).view("u1"))
    shift = 999.0
    if n >= 40:
        delta = ref.q[shared].astype(np.int32) - new.q[shared]
        # Median only for detecting change, never for new depth values.
        shift = float(np.median(np.abs(delta)) * (1.0 / 64.0))

    def fail():
        return Difference(n / max(union, 1), n, shift, 999.0, 0)

    if not flow or n < 40 or n < 0.40 * union:
        return fail()
    x, y, w, h = ref.box
    x0 = max(0, 4 * x - 10)
    y0 = max(0, 4 * y - 10)
    roi = np.s_[y0 : 4 * (y + h) + 10, x0 : 4 * (x + w) + 10]
    a, b = ref.preview[roi], new.preview[roi]
    mask = cv2.resize(shared.view("u1"), (640, 360), interpolation=cv2.INTER_NEAREST)[roi]
    pts = cv2.goodFeaturesToTrack(a, 48, 0.012, 4.0, mask=mask, blockSize=5)
    if pts is None or len(pts) < 7:
        return fail()
    settings = dict(
        winSize=(13, 13),
        maxLevel=1,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 12, 0.02),
    )
    pos, ok, res = cv2.calcOpticalFlowPyrLK(a, b, pts, None, **settings)
    back, ok2, _ = cv2.calcOpticalFlowPyrLK(b, a, pos, None, **settings)
    good = (
        (ok.ravel() != 0)
        & (ok2.ravel() != 0)
        & (res.ravel() < 17.0)
        & (np.linalg.norm((back - pts)[:, 0], axis=1) < 0.70)
    )
    count = np.count_nonzero(good)
    if count < 7 or count < 0.36 * len(pts):
        return fail()
    flow = 2.0 * np.linalg.norm((pts - pos)[good, 0], axis=1)
    return Difference(n / max(union, 1), n, shift, float(np.quantile(flow, 0.70)), int(count))


@dataclass(frozen=True)
class Decision:
    seq: int
    status: str
    settled: int = 0
    pulse: bool = False
    active: bool = False
    shift: Difference | None = None


class Selector:
    """One stream, one fixed calibrated camera. No known distances or pose times.

    The caller decides whether a physical history channel can admit a new
    command. "pulse" asks for such a command now, never retroactively.
    A gap is terminal. Use a fresh Selector after a confirmed session reset.
    """

    def __init__(self, cam):
        self.plane = Surface(cam)
        self.previous = None
        self.failure = None
        self.sample = None
        self.locked = None
        self.witness = None
        self.settled = 0
        self.requests = []
        self.lastseq = None
        self.recent = deque(maxlen=WAIT)

    def cut(self, why):
        self.failure = self.failure or str(why)
        self.previous = self.sample = self.locked = self.witness = None
        self.settled = 0
        self.recent.clear()

    def observe(self, frame, *, available=True):
        try:
            need(
                isinstance(frame, wire.Frame)
                and not frame.full
                and frame.confidence_mask == wire.CONF_LIVE,
                "only_live",
            )
            if self.previous is not None:
                need(frame.follows(self.previous, period=(600000, 710526)), "live_cut")
            else:
                need(self.lastseq is None, "cannot_switch_feeds")
            self.previous = frame
            return self._step(frame.seq, frame.preview, frame.q, frame.conf, frame.crc, available)
        except ValueError as exc:
            self.cut(exc)
            raise

    def feed(self, seq, preview, q, conf, crc, *, available=True):
        """Public LIVE-equivalent offline inputs. Caller independently verifies the CRC."""
        try:
            need(self.previous is None, "cannot_switch_feeds")
            return self._step(seq, preview, q, conf, crc, available)
        except ValueError as exc:
            self.cut(exc)
            raise

    def _step(self, seq, preview, q, conf, crc, available):
        need(not self.failure and type(available) is bool, "cut_or_invalid_command_channel")
        need(
            type(seq) is int
            and 0 <= seq <= wire.MASK32
            and (self.lastseq is None or wire.forward(self.lastseq, seq) == 1),
            "frame_gap",
        )
        need(type(crc) is int and 0 <= crc <= wire.MASK32 and crc not in self.recent, "repeated_live")
        self.lastseq = seq
        self.recent.append(crc)
        need(
            all(isinstance(f, np.ndarray) and f.shape == hd_probe.HD for f in (q, preview, conf))
            and q.dtype == np.uint16
            and preview.dtype == conf.dtype == np.uint8,
            "live_layout",
        )
        need(cv2.countNonZero(cv2.bitwise_and(conf, 255 - wire.CONF_LIVE)) == 0, "not_masked")
        if self.previous is None:
            need(cv2.countNonZero(cv2.LUT(preview, LEGAL)) == 0, "not_live_preview")
        try:
            obj = self.plane.locate(q, conf, preview)
        except (ValueError, np.linalg.LinAlgError) as e:
            if self.plane.level is not None:
                raise ValueError("support_lost") from e
            self.sample = None
            self.settled = 0
            return Decision(seq, "search_support")
        if obj is None:
            self.sample = None
            self.settled = 0
            return Decision(seq, "no_target")
        # Once requested, check against the frozen pose. No cumulative drift by
        # taking a slowly displaced predecessor as the reference.
        shift = None
        if self.locked is not None:
            shift = difference(self.locked, obj)
            if shift.steady or (
                coverage.can_check(shift) and self.witness is not None
                and coverage.agrees(self.witness, coverage.collect(self.plane, obj, q, conf, STEP),
                                    self.locked.occupancy, obj.occupancy)
            ):
                self.sample = None
                self.settled = 0
                return Decision(seq, "held", 0, False, True, shift)
            if not shift.distinct and not (
                shift.disparity_px > 0.21 and opposed_depth(self.locked, obj)
            ):
                self.sample = None
                self.settled = 0
                return Decision(seq, "uncertain", 0, False, False, shift)
        if self.sample is not None:
            shift = difference(self.sample, obj)
            if not shift.steady:
                self.sample = None
        if self.sample is None:
            self.sample = obj
            self.settled = 1
            return Decision(seq, "candidate", 1, False, False, shift)
        self.settled += 1
        if self.settled < WAIT or not available:
            return Decision(
                seq, "settling" if self.settled < WAIT else "busy", self.settled, False, False, shift
            )
        self.requests.append(seq)
        self.locked = obj
        self.witness = coverage.collect(self.plane, obj, q, conf, STEP)
        self.sample = None
        self.settled = 0
        return Decision(seq, "request", WAIT, True, True, shift)
