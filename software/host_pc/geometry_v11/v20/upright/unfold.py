"""Standing cuboid from columns in a gravity-aligned virtual image.

The only depths come from the existing native FPGA disparities. Image
correlations measure transitions across silhouettes, never a new disparity.
In the virtual image u=fX/Z, v=fY/Z, inverse depth q=fB/Z. A vertical wall
gives a line q(u). Two visible faces meet at a common corner, with ground
slopes tied by a right angle.
"""

import numpy as np
import cv2
from scipy.optimize import least_squares
from scipy.ndimage import gaussian_filter1d
from ... import panels
from ...optics import projective
from ...panels import need


class Upright:
    def __init__(self, s):
        xyz = s.foreground()
        n = s.ground.n
        r = panels.unit(np.array([1.0, 0.0, 0.0]) - n[0] * n)
        b = np.cross(n, r)
        # Rotate for gravity without changing left/right epipolar geometry.
        self.basis = np.array([r, -n, b])
        self.s = s
        f = self.f = s.cam["fx"]
        pts = xyz @ self.basis.T
        x, y = pts[:, :2].T * f / pts[:, 2]
        q = s.fb / pts[:, 2]
        l, h = np.percentile(x, [1.0, 99.0])
        t, m = np.percentile(y, [1.0, 99.0])
        self.l, self.h, self.t, self.m = l, h, t, m
        self.w = h - l
        self.height = m - t
        self.margin = np.clip(0.12 * self.w, 10, 32)
        need(self.height > 24 and self.w > 28, "too_few_columns")
        self.d0 = np.median(q)
        self.data = (x, y, q)
        self.b = s.cam["baseline_mm"]

    def rays(self, x, y):
        a, v = np.broadcast_arrays(x, y)
        return np.stack([a / self.f, v / self.f, np.ones_like(a)], -1) @ self.basis

    def image(self, index, x, y, d=0.0):
        c = self.s.cam
        k = self.rays(x, y)
        need((k[..., 2] > 0.1).all(), "behind_projection")
        rx, ry, rz = np.moveaxis(k, -1, 0)
        dx = c["cx"] + self.f * rx / rz - index * (d / rz + c["d_cx"])
        dy = c["cy"] + c["fy"] * ry / rz
        return cv2.remap(
            self.s.eyes[index],
            dx.astype("f"),
            dy.astype("f"),
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )

    def slab(self):
        """Mean column gradients and stereo agreement in the elevation band."""
        a = np.linspace(0.16, 0.8, min(111, int(self.height * 0.66)))
        x = np.arange(np.floor(self.l - self.margin - 8), self.h + self.margin + 8, 0.25)
        y = self.t + a[:, None] * self.height
        z = np.stack([self.image(j, x, y, self.d0) for j in (0, 1)])
        h = z - gaussian_filter1d(z, 3.0, axis=1)
        scale = np.sqrt((h * h).mean(1))
        rho = (h[0] * h[1]).mean(0) / np.sqrt(np.prod(scale**2 + 1.5**2, axis=0))
        g = z[:, :, 8:] - z[:, :, :-8]
        edge = np.pad(abs(g.mean(1)).mean(0), 4)
        ae = np.pad(np.abs(g).mean((0, 1)), 4)
        return x, z.mean(1).mean(0), edge, ae, rho, scale.mean(0)

    def ends(self):
        """Pick two transitions from decorrelated background to consistent carton."""
        x, I, e, a, r, sd = self.slab()
        z = np.arange(12, len(x) - 12)
        t = np.maximum(r, -0.2)
        signal = np.array([t[z + 4 * j] - t[z - 4 * j] for j in (1, 2, 3)]).mean(0)
        positions = []
        for init, direction in ((self.l, 1), (self.h, -1)):
            near = abs(x[z] - init) < self.margin
            ranks = (
                np.minimum(0.25, e[z] / 98) + np.minimum(0.16, a[z] / 130) + signal * direction
            ) * np.exp(-0.5 * ((x[z] - init) / (0.56 * self.margin)) ** 2)
            candidates = np.where(near, ranks, -2.0)
            best = candidates.argmax()
            need(candidates[best] > 0.18, "no_stereo_transition")
            positions.append(x[z][best])
        return np.array(positions)

    def rib(self, ends):
        """Fit a concave two-line envelope in disparity space, independent of print."""
        l, h = ends
        w = h - l
        x, y, q = self.data
        ok = (
            (x > l + 1)
            & (x < h - 1)
            & (y > self.t + 0.14 * self.height)
            & (y < self.t + 0.83 * self.height)
        )
        slots = 48
        i = np.clip(((x - l) * slots / w).astype(int), 0, slots - 1)
        data = np.column_stack((x, q))
        cols = np.array(
            [
                np.median(data[(i == v) & ok], axis=0)
                for v in range(slots)
                if ((i == v) & ok).sum() >= 3
            ]
        )
        need(len(cols) > 12, "few_columns")
        u, dc = cols.T
        U = u / self.f

        def model(theta, hinge):
            a = np.cos(theta)
            b = np.sin(theta)
            p = np.minimum((a + b * U) / (a + b * hinge), (b - a * U) / (b - a * hinge))
            return p

        need(h - l > 40.0, "short_horizontal_span")
        t, c = np.meshgrid(
            np.radians(np.arange(6, 85, 3)), np.linspace(l + 0.08 * w, h - 0.08 * w, 33)
        )
        z = model(t.reshape(-1, 1), c.reshape(-1, 1) / self.f)
        with np.errstate(divide="ignore", invalid="ignore"):
            expected = np.median(dc / z, 1)

        dist = np.mean(np.log1p(((expected[:, None] * z - dc) / 0.095) ** 2), 1)
        dist[(z <= 0).any(1)] = np.inf
        dist[~np.isfinite(dist)] = np.inf
        best = dist.argmin()
        need(np.isfinite(dist[best]), "indeterminate_walls")
        start = [t.flat[best], c.flat[best], expected[best]]
        out = least_squares(
            lambda p: p[2] * model(p[0], p[1] / self.f) - dc,
            start,
            bounds=([0.02, l + 3, 0.6 * self.d0], [1.55, h - 3, 1.8 * self.d0]),
            loss="cauchy",
            f_scale=0.08,
        )
        need(out.success and np.isfinite(out.x).all(), "wall_optimization")
        mad = float(np.median(abs(out.fun)))
        # Require evidence on both sides. Never build a second wall out of one line.
        left = u < out.x[1]
        need(min(left.sum(), (~left).sum()) >= 3 and mad < 0.25, "unsupported_hinge")
        return (*out.x, mad, cols)

    def spans(self, l, h, t, k, D):
        """Recover ground lengths from silhouette positions and the crease."""
        a, b = np.cos(t), np.sin(t)
        z0 = self.s.fb / D
        need(min(a * self.f + b * l, b * self.f - a * h) > 0.01 * self.f, "end_on")
        A = z0 * (k - l) / (a * self.f + b * l)
        B = z0 * (h - k) / (b * self.f - a * h)
        depth = lambda u: D * np.minimum(
            (a + b * u / self.f) / (a + b * k / self.f), (b - a * u / self.f) / (b - a * k / self.f)
        )
        return A, B, depth

    def roof(self, x, t, k, d):
        """Search the far edge for a roof below eye level, near edge above eye level."""

        u, v, Z = self.spans(*x, t, k, d)
        height = self.s.ground.h
        a, b = np.cos(t), np.sin(t)
        anchor = self.s.fb / d
        up = anchor + a * v + b * u
        ufar = (k / self.f * anchor - a * u + b * v) * self.f / up
        l, h = x
        scalings = (np.array([l, ufar, h]), np.array([Z(l), self.s.fb / up, Z(h)]))
        X = np.linspace(l + 0.045 * (h - l), h - 0.045 * (h - l), min(int(h - l), 180))
        back = np.interp(X, *scalings)
        near = Z(X)
        # y is expressed in pixels at median depth
        delta = self.t + np.arange(
            -max(15.0, self.height * 0.15), max(15.0, self.height * 0.15), 0.25
        )
        D = np.where(delta[:, None] > 0, back, near)
        y = delta[:, None] * D / self.d0
        img = np.stack([self.image(index, X, y, D) for index in range(2)])
        # A silhouette usually shows decorrelated walls outside and aligned inside.
        w = img - gaussian_filter1d(img, 3, axis=-1)
        corr = (w[0] * w[1]).mean(-1) / np.sqrt(np.prod(np.mean(w * w, axis=-1) + 1, axis=0))
        G = img[:, 8:] - img[:, :-8]
        base = np.mean(np.minimum(abs(G) / 22.0, 1.0), axis=(0, 2))
        same = np.mean(abs(np.mean(np.clip(G / 24.0, -1.0, 1.0), -1)), 0)
        contrast = np.pad(0.5 * (base + same), 4)
        iz = np.arange(12, len(delta) - 12)
        gap = np.mean([corr[iz + a] - corr[iz - a] for a in [5, 8, 12]], axis=0)
        peak = np.median(abs(G.mean(axis=0)), axis=-1)
        amplitude = np.tanh(peak / 65.0)
        merit = contrast[iz] * 0.60 + np.pad(amplitude, 4)[iz] * 0.40 + 0.13 * gap
        merit *= np.exp(-0.5 * ((delta[iz] - self.t) / max(6.0, self.height * 0.078)) ** 2)
        best = iz[merit.argmax()]
        need(merit.max() > 0.27, "missing_roof")
        return height - delta[best] * self.b / self.d0

    def pose(self, x, t, k, d, H):
        A, B, Z = self.spans(*x, t, k, d)
        a, b = np.cos(t), np.sin(t)
        axes = np.array([[0.0, -1.0, 0.0], [-a, 0, b], [b, 0, a]]) @ self.basis
        hinge = np.array([k * self.b / d, self.s.ground.h, self.s.fb / d]) @ self.basis
        dims = np.array([H, A, B])
        return projective.Pose(hinge + 0.5 * dims @ axes, axes, dims, self.s.cam)

    def start(self):
        ends = self.ends()
        t, k, d, mad, _ = self.rib(ends)
        H = self.roof(ends, t, k, d)
        need(H > 0.0, "reversed_height")
        self.rib_mad = mad
        return self.pose(ends, t, k, d, H)
