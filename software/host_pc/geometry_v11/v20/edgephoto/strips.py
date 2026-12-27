"""Gather integer sensor pixels around an independently projected 3-D edge."""
from dataclasses import dataclass

import numpy as np

from ...joint import lines
from ...panels import need
from ..registration.faces import Local

HALF = 7.


@dataclass(frozen=True, repr=False)
class Segment(Local):
    a: int
    b: int
    outer: bool
    line: np.ndarray       # left/right reference points at t=0 and t=1
    normal: np.ndarray     # calibrated 2D normal; outward for silhouettes
    length: np.ndarray
    depth: np.ndarray      # depths at t=0 and t=1
    other: object = None

    def location(self, eye, fraction):
        u = np.asarray(fraction)
        lam = u*self.depth[1]/((1-u)*self.depth[0]+u*self.depth[1])
        a, b = self.line[eye]
        return a + lam[..., None]*(b-a)

    def inverse(self, eye, uv):
        a, b = self.line[eye]
        delta = uv-a
        lam = (delta @ (b-a)) / self.length[eye]**2
        u = lam*self.depth[0] / ((1.-lam)*self.depth[1]+lam*self.depth[0])
        return u, delta @ self.normal[eye]

    def gap(self, eye, at):
        """Position of a nearby parallel edge along this edge's normal."""
        if self.other is None:
            return None
        p = self.location(eye, at)
        q, _ = self.other.line[eye]
        n = self.other.normal[eye]
        step = (q-p) @ n / (n @ self.normal[eye])
        x, _ = self.other.inverse(eye, p+step[..., None]*self.normal[eye])
        return np.where((x >= 0.) & (x <= 1.), step, np.inf)


def segments(xyz, cam):
    proj = lines.projection(xyz, cam)
    out = []
    for a, b, outer in lines.visible(xyz, cam):
        v = proj[:, b]-proj[:, a]
        length = np.linalg.norm(v, axis=-1)
        if min(length) < 12.:
            continue
        normal = v[:, ::-1]*[-1., 1.]/length[:, None]
        if outer and normal[0] @ (proj[0].mean(0)-proj[0, a]) > 0.:
            normal = -normal
        out.append(Segment(a, b, outer, proj[:, [a, b]], normal, length, xyz[[a, b], 2]))
    for e in out:
        candidates = []
        for partner in out:
            if e is partner or e.a ^ e.b != partner.a ^ partner.b:
                continue
            if abs(e.normal[0] @ partner.normal[0]) < .90:
                continue
            new = Segment(e.a, e.b, e.outer, e.line, e.normal, e.length, e.depth, partner)
            distance = np.median(abs(new.gap(0, np.linspace(.10, .90, 9))))
            if distance < HALF+2.:
                candidates.append((distance, new))
        yield min(candidates, key=lambda pair: pair[0])[1] if candidates else e


@dataclass(frozen=True, repr=False)
class Strip(Local):
    along: np.ndarray
    normal: np.ndarray
    tangent: np.ndarray
    values: np.ndarray      # n × 2 disjoint temporal means
    jac: np.ndarray         # d rectified normal distance / d raw xy


def collect(frames, grid, edge, eye):
    """One gather per physical raw pixel with no image interpolation."""
    a, b = edge.line[eye]
    count = int(np.ceil(edge.length[eye]*2.))+1
    line = np.linspace(a, b, count)
    curve, _, back = grid.forward(eye, line)
    major = int(np.argmax(abs(curve[-1]-curve[0])))
    minor = 1-major
    turn = 1 if curve[-1, major] >= curve[0, major] else -1
    need((turn*np.diff(curve[:, major]) > 0.).all(), "bent_chart")
    _, picks = np.unique(np.rint(curve[:, major]), return_index=True)
    center = np.rint(curve[picks]).astype(int)
    step = np.arange(-15, 16)
    xy = np.broadcast_to(center[:, None, :], (len(center), len(step), 2)).copy()
    xy[:, :, minor] += step
    delta = xy - curve[picks, None]
    start = line[picks, None] + np.einsum("nij,nkj->nki", back[picks], delta)
    ok = np.all((start >= 1.) & (start < [1279., 719.]) & (xy >= 0) &
                (xy < [1280, 720]), axis=-1)
    need(int(ok.sum()) > 50, "raw_border")
    xy = xy[ok]
    uv, back = grid.inverse(eye, xy, start[ok])
    u, t = edge.inverse(eye, uv)
    valid = (u > 0.) & (u < 1.) & (abs(t) <= HALF)
    need(valid.sum() > 60, "insufficient_raw_band")
    x, y = xy[valid].T
    field = "raw_left" if eye == 0 else "raw_right"
    values = np.stack([f[field][y, x] for f in frames]).reshape(2, 4, -1).mean(1).T
    jac = edge.normal[eye] @ back[valid]
    return Strip(u[valid], t[valid], u[valid]*edge.length[eye], values, jac)
