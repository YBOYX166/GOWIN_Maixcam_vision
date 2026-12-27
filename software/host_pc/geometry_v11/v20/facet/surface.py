"""Sparse connected *planes* from stationary native disparity, without a table."""
from dataclasses import dataclass

import cv2
import numpy as np

from ... import panels
from ...panels import need
from .. import hd_probe, wire

STEP = 4
KERNEL = np.ones((3, 3), np.uint8)


def measured(frames, cam):
    """An observed order statistic per physical pixel. No image interpolation."""
    h, w = hd_probe.HD
    stable = np.zeros((h, w), bool)
    raw = np.zeros((h, w), np.uint16)
    for y in range(0, h, 40):
        band = slice(y, y+40)
        q, conf = (np.stack([f[k][band] for f in frames]) for k in ("disp_q", "conf"))
        ok = wire.reliable(q, conf) & (q < 96*64)
        rank = np.sort(np.where(ok, q, np.uint16(65535)), axis=0)
        n = ok.sum(0)
        mid = np.take_along_axis(rank, n[None]//2, 0)[0]
        fixed = ok & (abs(q.astype("i")-mid) <= 24)
        trusted = (fixed.sum(0) >= 5) & (fixed[:4].sum(0) >= 2) & (fixed[4:].sum(0) >= 2)
        trusted &= (mid > 64.*(2.+cam["d_cx"])) & (np.arange(w)*64 >= 5*64+mid)
        stable[band] = trusted
        raw[band] = mid
    return raw, stable


class View:
    def __init__(self, frames, cam):
        need(len(frames) == 8 and all(f.dtype == wire.DTYPE and f.shape == hd_probe.HD
             and not f.flags.writeable for f in frames), "native_hd_required")
        self.cam = hd_probe.camera(cam, require_hd=True)
        self.fb = cam["fx"]*cam["baseline_mm"]
        self.raw, self.valid = measured(frames, cam)
        h, w = hd_probe.HD
        gh, gw = h//STEP, w//STEP
        self.shape = (gh, gw)
        # Use a single original sample close to each cell centre. Keep its
        # actual address, not the coordinates of the bin that contains it.
        yy, xx = np.indices(self.shape, dtype=np.int32)
        address = np.full(self.shape, -1, np.int32)
        priority = sorted(np.ndindex(STEP, STEP), key=lambda k: sum((a-1.5)**2 for a in k))
        for dy, dx in priority:
            q = self.valid[dy::STEP, dx::STEP] & (address < 0)
            address[q] = (yy[q]*STEP+dy)*w + xx[q]*STEP+dx
        self.keep = address >= 0
        self.y, self.x = np.divmod(address, w)
        self.disp = np.where(self.keep, self.raw[self.y, self.x]/64.-cam["d_cx"], 0.)
        self.uv = np.column_stack((self.x[self.keep], self.y[self.keep]))
        self.code = self.disp[self.keep]
        self.rays = panels.rays(self.uv, self.cam)
        self.ground = None

    def seeds(self, size=7):
        """Local affine fits in the pixel's own calibrated ray, via box sums."""
        y, x = np.mgrid[2:self.shape[0]-2:4, 2:self.shape[1]-2:4]

        def total(values):
            return cv2.boxFilter(np.asarray(values, float), -1, (size, size), normalize=False,
                                 borderType=cv2.BORDER_CONSTANT)[y, x]

        count = total(self.keep)
        inv = 1./np.maximum(1., count)
        u, v = self.x*self.keep, self.y*self.keep
        d = self.disp
        a, b, c = (total(k)*inv for k in (u, v, d))
        xx, yy, xy = total(u*u)*inv-a*a, total(v*v)*inv-b*b, total(u*v)*inv-a*b
        xd, yd = total(u*d)*inv-a*c, total(v*d)*inv-b*c
        det = xx*yy-xy**2
        du = (yy*xd-xy*yd)/np.maximum(1.e-8, det)
        dv = (xx*yd-xy*xd)/np.maximum(1.e-8, det)
        noise = np.sqrt(np.maximum(0., total(d*d)*inv-c*c-du*xd-dv*yd))
        ok = (self.keep[y, x] & (count >= .36*size**2) & (det > 80.) &
              (noise < .23) & (abs(d[y, x]-c-du*(u[y, x]-a)-dv*(v[y, x]-b)) < .22))
        cam = self.cam
        term = c + du*(cam["cx"]-a) + dv*(cam["cy"]-b)
        order = np.argsort(-(count/(.075+noise))[ok])
        coeff = np.column_stack([du[ok]*cam["fx"], dv[ok]*cam["fy"], term[ok]])
        return zip(x[ok][order], y[ok][order], coeff[order], strict=True)


@dataclass(frozen=True)
class Plane:
    idx: np.ndarray
    normal: np.ndarray
    offset: float
    noise: float
    limits: np.ndarray


def connected(view, start, p):
    # A small binary closing allows an occasional missed *cell*. Only
    # original trusted samples can vote on a metric surface.
    pred = view.rays@p
    inlier = abs(view.code-pred) < .22
    field = np.zeros(view.shape, np.uint8)
    field[view.keep] = inlier
    # An unrelated plane crosses the extrapolation in a long, thin rail.
    # A flood on inliers alone would attach that entire rail to this face.
    dense = cv2.boxFilter(field, -1, (5, 5), normalize=False) >= 12
    joined = cv2.morphologyEx(field & dense, cv2.MORPH_CLOSE, KERNEL)
    if not joined[start[1], start[0]]:
        return np.empty(0, int)
    cv2.floodFill(joined, None, start, 2, flags=8)
    rim = cv2.dilate((joined == 2).astype("u1"), KERNEL)
    return np.flatnonzero(inlier & (rim[view.keep] != 0))


def grow(view, start, p):
    for _ in range(4):
        ids = connected(view, start, p)
        if len(ids) < 24:
            return None
        obs = ids[::max(1, len(ids)//3500)]
        ray, d = view.rays[obs], view.code[obs]
        old = p
        for limit in (.25, .18, .14):
            w = np.maximum(0., 1.-((ray@p-d)/limit)**2)**2
            if w.sum() < 12.:
                break
            normal = (ray.T*w)@ray
            if np.linalg.cond(normal) > 5.e6:
                return None
            p = np.linalg.solve(normal, (ray.T*w)@d)
        if np.max(abs(ray@(p-old))) < .012:
            break
    ids = connected(view, start, p)
    if len(ids) < 24:
        return None
    r = abs(view.rays[ids]@p-view.code[ids])
    scale = np.linalg.norm(p)
    if scale <= 1.e-8:
        return None
    uv = view.uv[ids]
    bounds = np.array([uv.min(0), uv.max(0)])
    return Plane(ids, p/scale, view.fb/scale, float(np.median(r)), bounds)


def planes(view, large=None):
    need(len(view.uv) >= 100, "sparse_timeline")
    used = np.zeros(len(view.uv), bool)
    address = np.zeros(view.shape, int)
    address[view.keep] = np.arange(len(view.uv))
    output = []
    for x, y, p in view.seeds():
        if used[address[y, x]]:
            continue
        patch = grow(view, (int(x), int(y)), p)
        if patch is None:
            continue
        keep = np.mean(~used[patch.idx])
        used[patch.idx] = True
        lo, hi = patch.limits
        if (large is not None and len(patch.idx) >= .1*len(view.uv)
                and np.max((hi-lo)/[1280., 720.]) > .6 and keep >= .55):
            large.append(patch)
        if (keep < .55 or (lo < 5).any() or (hi >= [1275, 715]).any()
                or min(hi-lo) < 13 or patch.noise > .12):
            continue
        output.append(patch)
    return sorted(output, key=lambda a: -len(a.idx)/(.08+a.noise))[:20]
