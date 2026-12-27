"""Analytic material-plane correspondences for independently moved optical poses.

Only an in-memory registered print is matched. A relay through a third
carton is never supported. Pixel offsets need not have the same scale or
direction in each view. The independent initial pose supplies that metric.
"""

from dataclasses import dataclass
import cv2
import numpy as np

from ...optics import projective
from ...panels import need
from ..registration.faces import Local
from ..faceprint import ties


def triple(index):
    return np.array(index)[[0, 1, 3]]


def basis(pose, index, eye):
    a, b, d = pose.points()[triple(index)]
    c = ties.calibration(pose.cam, eye)
    m = c[:, :3] @ np.column_stack((b - a, d - a, a))
    m[:, 2] += c[:, 3]
    return m


def uvmap(m, xy):
    """Back-project measured pixels to unit paper and return d(uv)/d(xy)."""
    inv = np.linalg.inv(m)
    raw = ties.homogeneous(xy) @ inv.T
    need(raw[:, 2].min() > 1e-8, "behind_surface")
    alpha = raw[:, :2] / raw[:, 2, None]
    need(alpha.min() > -0.05 and alpha.max() < 1.05, "match_off_cardboard")
    J = (inv[:2, :2] - alpha[:, :, None] * inv[2, :2]) / raw[:, 2, None, None]
    return alpha, J


@dataclass(frozen=True, repr=False)
class Side(Local):
    visit: int
    eye: int
    index: tuple
    xy: np.ndarray

    def pull(self, p, lift=None):
        """Implicit derivative, image observation fixed throughout."""
        uv, inv = uvmap(basis(p, self.index, self.eye), self.xy)
        if lift is None:
            return uv, inv
        pts, jac, _ = p.differential()
        sel = triple(self.index)
        a = np.column_stack((1.0 - uv.sum(1), uv))
        xyz = a @ pts[sel]
        dj = (a @ jac[sel].reshape(3, -1)).reshape(-1, 3, 9)
        dr = projective.optical(p.cam, xyz, dj)[1][self.eye]
        return uv, -inv @ dr @ lift


@dataclass(frozen=True, repr=False)
class Link(Local):
    A: Side
    B: Side
    precision: np.ndarray

    @classmethod
    def calibrated(cls, a, b, poses):
        # Cholesky whitening in *both* sensors. Fix this metric at
        # acquisition; shrinking a face cannot lower its own weight.
        da, db = (r.pull(poses[r.visit])[1] for r in (a, b))
        matrix = da @ da.transpose(0, 2, 1) + db @ db.transpose(0, 2, 1)
        return cls(a, b, np.linalg.inv(np.linalg.cholesky(matrix * 0.5)))

    def residual(self, poses, lifts=None):
        i, j = self.A.visit, self.B.visit
        x, first = self.A.pull(poses[i], None if lifts is None else lifts[i])
        y, last = self.B.pull(poses[j], None if lifts is None else lifts[j])
        e = (self.precision @ (x - y)[:, :, None])[:, :, 0]
        if lifts is None:
            return e
        jac = np.concatenate(
            (first[:, :, :6], -last[:, :, :6], first[:, :, 6:] - last[:, :, 6:]), axis=2
        )
        return e, (self.precision @ jac).reshape(-1, 15)


def extent(M):
    uv = ties.xy_from(ties.homogeneous(np.array([[0, 0], [1, 0], [1, 1], [0, 1]])), M)
    sizes = np.linalg.norm(np.roll(uv, -1, axis=0) - uv, axis=1)
    return sizes.reshape(2, 2).min(0)


def paper(M, source, origin, w, h):
    frame = M @ np.diag([1.0 / (w - 1.0), 1.0 / (h - 1.0), 1.0])
    transform = frame.copy()
    transform[:2] -= origin[:, None] * frame[2]
    # Pre-filter downsampled artwork in source image, before interpolation.
    scale = min(6.0, float(np.mean(extent(M) / np.array([w, h]))))
    if scale > 1.35:
        source = cv2.GaussianBlur(source, (0, 0), 0.45 * scale)
    raw = cv2.warpPerspective(
        source, transform, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    )

    low, high = np.percentile(raw, [5, 95])
    mapped = np.clip((raw - low) * (180.0 / max(float(high - low), 18.0)) + 37.0, 0.0, 255.0)
    return frame, np.rint(mapped).astype("u1")


def collect(problem, held):
    choices = []
    poses = [v.pose for v in problem.visits]
    for i, j, patch in problem.links:
        for eye in [0, 1]:
            sides = ((i, patch.first), (j, patch.second))
            H = [basis(poses[n], idx, eye) for n, idx in sides]
            ideal = np.minimum(*[extent(m) for m in H])
            w, h = np.rint(ideal * min(1.0, 320.0 / ideal.max())).astype(int)
            if min(w, h) < 36:
                continue
            group = []
            for M, (n, idx) in zip(H, sides, strict=True):
                v = problem.visits[n]
                src = (v.held if held else v.fit)[eye]
                group.append(paper(M, src, v.origin, w, h))
            pair = ties.correspond(group[0][1], group[1][1])
            if pair is None:
                continue
            local = []
            for (n, idx), (m, _), xy in zip(sides, group, pair, strict=True):
                points = ties.xy_from(ties.homogeneous(xy), m)
                local.append(Side(n, eye, idx, points))
            choices.append(Link.calibrated(*local, poses))
    need(choices, "no_transfer")
    for i in range(len(poses)):
        need({t.A.eye for t in choices if i in (t.A.visit, t.B.visit)} == {0, 1}, "one_eye_transfer")
    return tuple(choices)
