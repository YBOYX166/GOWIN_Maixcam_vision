"""Turn-to-turn planar print matches in the material frame, independent of yaw input."""

from dataclasses import dataclass
from itertools import combinations
import cv2
import numpy as np
from ...joint import lines
from ...panels import need


def normaliser(layout):
    # Orient all long axes in a common half-plane in the tangent plane.
    # A sign change beyond 90 degrees requires another physical face.
    longs = np.where(layout.along[:, None], layout.x, layout.y)
    first = longs[0]
    support = longs @ first
    need(np.min(abs(support)) > 0.075, "indeterminate_long_side")
    flip = np.sign(support)[:, None]
    across = longs * flip
    n = np.cross(layout.vertical, across)
    # Layout's second axis need not be right-handed. Angles parameterise
    # different directions, kept in this table during all iterations.
    du = np.where(layout.along[:, None], layout.y, -layout.x) * flip
    return across, n, np.sign(np.sum(du * n, axis=1))


@dataclass(frozen=True)
class Print:
    view: int
    eye: int
    # normal to the side at +/- half the given dimension
    axis: int
    side: int
    focal: np.ndarray
    slope: float


def calibration(cam, eye):
    fx, fy = cam["fx"], cam["fy"]
    return np.array(
        [
            [fx, 0, cam["cx"] - eye * cam["d_cx"], -eye * fx * cam["baseline_mm"]],
            [0, fy, cam["cy"], 0],
            [0, 0, 1, 0],
        ],
        float,
    )


def axes(basis, p):
    a, b, sign = basis
    t = (p[6:] * sign)[:, None]
    return np.stack([np.cos(t) * a + np.sin(t) * b, np.cos(t) * b - np.sin(t) * a])


def frame(print_, p, pair, up):
    i, n = print_.view, print_.axis
    O = p[3:6] + print_.side * pair[n, i] * p[n] / 2
    local = np.column_stack([pair[1 - n, i], -up, O])
    K = print_.focal
    plane = K[:, :3] @ local
    plane[:, 2] += K[:, 3]
    return plane


def homogeneous(xy):
    return np.column_stack((xy, np.ones(len(xy))))


def xy_from(target, M):
    rays = target @ M.T
    need((abs(rays[:, 2]) > 1e-9).all(), "ray_at_infinity")
    return rays[:, :2] / rays[:, 2, None]


def heads(p, cam, unit):
    for n in [0, 1]:
        for i in range(3):
            for eye in [0, 1]:
                v = np.array([eye * cam["baseline_mm"], 0, 0]) - p[3:6]
                d = v @ unit[n, i]
                slope = (abs(d) - 0.5 * p[n]) / np.linalg.norm(v)
                extent = p[1 - n] * cam["fx"] / p[5]
                if slope < 0.18 or slope * extent < 20:
                    continue
                yield Print(i, eye, n, 1 if d > 0 else -1, calibration(cam, eye), slope)


def chart(p, axis, cam):
    scale = min(cam["fx"] / p[5], 1.5, 480.0 / max(p[2], p[1 - axis]))
    w, h = np.rint(np.array([p[1 - axis], p[2]]) * scale).astype(int)
    return (w, h), np.array([[1, 0, -(w - 1) * 0.5], [0, 1, -(h - 1) * 0.5], [0, 0, scale]], float)


def correlation(A, B, p, q):
    k = np.arange(-5, 6)
    grid = np.stack(np.meshgrid(k, k), axis=-1).astype("f").reshape(-1, 2)

    def norm(img, xy):
        l = lines.sample(img, xy[:, None] + grid)
        l -= l.mean(axis=-1, keepdims=True)
        return l / np.maximum(11.0 * 2.5, np.linalg.norm(l, axis=-1, keepdims=True))

    return np.sum(norm(A, p) * norm(B, q), axis=-1)


def correspond(A, B):
    h, w = A.shape
    if min(w, h) < 36:
        return
    y, x = np.mgrid[0:h, 0:w]
    margin = np.minimum(np.maximum([11.0, 11.0], np.array([w, h]) * 0.11), 22.0)
    limit = np.array([w, h]) - margin
    mask = ((x >= margin[0]) & (y >= margin[1]) & (x <= limit[0]) & (y <= limit[1])).astype("u1")
    p = cv2.goodFeaturesToTrack(A, 120, 0.012, max(5, min(w, h) * 0.045), mask=mask, blockSize=5)
    if p is None or len(p) < 6:
        return
    p = p.reshape(-1, 2)
    cfg = dict(winSize=(19, 19), maxLevel=2, criteria=(3, 27, 0.008), minEigThreshold=1e-5)
    q, ok, _ = cv2.calcOpticalFlowPyrLK(A, B, p, None, **cfg)
    v, ok2, _ = cv2.calcOpticalFlowPyrLK(B, A, q, None, **cfg)
    keep = (
        (ok & ok2).ravel().astype(bool)
        & (np.linalg.norm(p - v, axis=1) < 0.7)
        & (np.linalg.norm(p - q, axis=1) < 15.0)
    )
    keep &= np.all((q >= margin - 2) & (q < limit + 2), axis=1)
    if keep.sum() < 6:
        return
    p, q = p[keep], q[keep]
    ncc = correlation(A, B, p, q)
    keep = ncc > 0.56
    if keep.sum() < 6:
        return
    p, q = p[keep], q[keep]
    # Robust planar flow consistency. No random sampling or RANSAC.
    X = homogeneous(p)
    offset = q - p
    w0 = np.ones(len(q))
    for _ in range(4):
        pred = X @ np.linalg.lstsq(X * w0[:, None], offset * w0[:, None], rcond=None)[0]
        dr = np.linalg.norm(offset - pred, axis=1)
        w0 = 1 / np.hypot(1, dr / 0.8)

    p, q = p[dr < 0.95], q[dr < 0.95]
    if len(p) < 6 or (np.ptp(p, axis=0) < [w * 0.22, h * 0.24]).any():
        return
    return p, q


@dataclass(frozen=True)
class Transfer:
    source: int
    dest: int
    p: np.ndarray
    q: np.ndarray

    def errors(self, matrix, inv):
        a, b = self.source, self.dest
        forward = xy_from(self.p, matrix[b] @ inv[a]) - self.q[:, :2]
        backward = xy_from(self.q, matrix[a] @ inv[b]) - self.p[:, :2]
        return np.column_stack((forward, backward)).ravel()


def aligned(a, b):
    # Match approximate blur after frontal resampling of oblique views.
    A, s = a
    B, t = b

    def blurred(image, ratio):
        r = 0.8 * max(0, ratio**-2 - 1) ** 0.5
        if r > 0.2:
            image = cv2.GaussianBlur(image, (0, 1), r)
        low, high = np.percentile(image, [4, 96])
        return np.rint(
            np.clip((image.astype("f") - low) * (185.0 / max(15, high - low)) + 36, 0, 255)
        ).astype("u1")

    return blurred(A, t), blurred(B, s)


@dataclass(frozen=True)
class Ties:
    basis: tuple
    vertical: np.ndarray
    planes: list
    pairs: list

    def errors(self, p):
        unit = axes(self.basis, p)
        matrix = np.stack([frame(z, p, unit, self.vertical) for z in self.planes])
        inv = np.linalg.inv(matrix)
        return np.concatenate([pair.errors(matrix, inv) for pair in self.pairs])

    def trace(self):
        return [
            (
                self.planes[t.source].axis,
                self.planes[t.source].eye,
                self.planes[t.source].view,
                self.planes[t.dest].view,
                len(t.p),
            )
            for t in self.pairs
        ]


def collect(layout, p, cam, eyes):
    basis = normaliser(layout)
    unit = axes(basis, p)
    planes = list(heads(p, cam, unit))
    physical = []
    samples = []
    for z in planes:
        M = frame(z, p, unit, layout.vertical)
        size, r = chart(p, z.axis, cam)
        img = eyes[z.view][z.eye]
        physical.append(M @ r)
        warped = cv2.warpPerspective(img, M @ r, size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        samples.append((warped, z.slope))
    matches = []
    for a, b in combinations(range(len(planes)), 2):
        first, last = planes[a], planes[b]
        if (first.axis, first.eye, first.side) != (
            last.axis,
            last.eye,
            last.side,
        ) or first.view == last.view:
            continue
        uv = correspond(*aligned(samples[a], samples[b]))
        if uv is None:
            continue
        left, right = uv
        obs = [homogeneous(xy_from(homogeneous(q), physical[n])) for n, q in [(a, left), (b, right)]]
        matches.append(Transfer(a, b, *obs))
    return Ties(basis, layout.vertical, planes, matches)
