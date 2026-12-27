"""Observed native Q6 points, support and independent single-burst starts."""
from dataclasses import dataclass

import cv2
import numpy as np

from ... import panels
from ...joint import lines
from ...optics import projective
from ...panels import need
from .. import hd_probe, wire


@dataclass(frozen=True)
class Support:
    n: np.ndarray
    h: float
    disparity: np.ndarray
    residual: float


def _floor(ray, code):
    """Require broad spatial support, positive vertical disparity gradient."""
    need(len(ray) >= 250, "unobserved_ground")
    rng = np.random.default_rng(10)
    sample = rng.integers(0, len(ray), (224, 3))
    a = ray[sample]
    b = code[sample]
    good = np.abs(np.linalg.det(a)) > .005
    normals = np.linalg.solve(a[good], b[good, :, None])[:, :, 0]
    lengths = np.maximum(1.e-9, np.linalg.norm(normals, axis=1))
    normals = normals[(normals[:, 1] > .72*lengths) & (np.abs(normals[:, 0]) < .25*lengths)]
    need(len(normals), "no_ground_orientation")
    k = rng.choice(len(ray), size=min(2500, len(ray)), replace=False)
    prob = np.maximum(0., 1.-np.abs(ray[k]@normals.T-code[k, None])/.32)
    p = normals[np.argmax(prob.sum(0))]
    for threshold in (.50, .35, .25, .22, .22):
        residual = np.abs(ray@p-code)
        w = np.maximum(0., 1.-(residual/threshold)**2)**2
        need(w.sum() >= max(120., len(ray)*.15), "no_dense_support")
        p = np.linalg.solve((ray.T*w)@ray, (ray.T*w)@code)
    keep = np.abs(ray@p-code) < .24
    n = -p/np.linalg.norm(p)
    span = np.ptp(ray[keep], axis=0)
    need(n[1] < -.72 and abs(n[0]) < .25 and span[0] > .22 and span[1] > .1,
         "narrow_ground")
    return p, float(np.median(np.abs(ray[keep]@p-code[keep])))


def mean(frames, key):
    img = np.zeros(frames[0].shape, np.float32)
    for f in frames:
        img += f[key]
    return img/len(frames)


class Scene:
    def __init__(self, frames, cam):
        self.cam = hd_probe.camera(cam, require_hd=True)
        need(len(frames) == 8 and all(f.dtype == wire.DTYPE and not f.flags.writeable
             and f.shape == hd_probe.HD for f in frames), "native_still_required")
        self.eyes = tuple(mean(frames, field) for field in ("left", "right"))
        self.fb = cam["fx"]*cam["baseline_mm"]
        step = 4
        self.step = step
        sy, sx = np.mgrid[0:cam["height"]:step, 0:cam["width"]:step]
        self.shape = sy.shape
        q, conf = (np.stack([f[name][::step, ::step] for f in frames])
                   for name in ("disp_q", "conf"))
        ok = wire.reliable(q, conf)
        count = ok.sum(0)
        sorted_q = np.sort(np.where(ok, q, np.uint16(65535)), axis=0)
        low = np.take_along_axis(sorted_q, np.maximum(0, count-1)[None]//2, axis=0)[0]
        high = np.take_along_axis(sorted_q, count[None]//2, axis=0)[0]
        code = (low.astype(float)+high)/128.-cam["d_cx"]
        use = ((count >= 5) & (ok[:4].sum(0) >= 2) & (ok[4:].sum(0) >= 2) &
               (code > 2.) & (sx-code-cam["d_cx"] >= 5))
        self.uv = np.column_stack([sx[use], sy[use]])
        self.rays = panels.rays(self.uv, cam)
        self.code = code[use]
        self.ground = None
        try:
            p, err = _floor(self.rays, self.code)
            self.ground = Support(-panels.unit(p), self.fb/np.linalg.norm(p), p, err)
        except (ValueError, np.linalg.LinAlgError):
            pass

    def foreground(self):
        """Sparse image occupancy for acquisition only. Never a metric input."""
        need(self.ground is not None, "no_support")
        terrain = self.rays @ self.ground.disparity
        margin = self.code - terrain
        fg = margin > max(.38, 5.*self.ground.residual)
        occupied = np.zeros(self.shape, np.uint8)
        x, y = (self.uv//self.step).T
        occupied[y[fg], x[fg]] = 1
        # A distant wall can touch the top of the near box in image space.
        # Flood only along continuous measured disparities. Never connect
        # foreground and horizon by closing their depth discontinuity.
        depth = np.zeros(self.shape, np.float32)
        depth[y, x] = self.code
        mask = np.pad(1-occupied, 1, constant_values=1)
        seeds = cv2.erode(occupied, np.ones((3, 3), np.uint8))
        slope = self.step*np.linalg.norm(self.ground.disparity[:2])/self.cam["fy"]
        step = float(np.clip(slope+3.*self.ground.residual, .75, 1.5))
        groups = []
        for sy, sx in np.argwhere(seeds):
            if mask[sy+1, sx+1]:
                continue
            area, _, _, (u, v, w, h) = cv2.floodFill(
                depth, mask, (int(sx), int(sy)), -1., step, step,
                8 | cv2.FLOODFILL_MASK_ONLY | (2 << 8))
            region = mask[v+1:v+1+h, u+1:u+1+w]
            if (min(w, h) >= 7 and area > max(120, .22*w*h) and min(u, v) >= 2
                    and u+w < mask.shape[1]-3 and v+h < mask.shape[0]-3):
                groups.append((area, np.flatnonzero(mask[y+1, x+1] == 2)))
            region[region == 2] = 1
        need(groups, "no_standing_object")
        groups.sort(key=lambda z: -z[0])
        need(len(groups) == 1 or groups[0][0] > 2*groups[1][0], "ambiguous_objects")
        selection = groups[0][1]
        need(len(selection) >= 80, "missing_body")
        return self.rays[selection]*(self.fb/self.code[selection, None])

    def seed(self):
        """Upright L-fit in metric space. The shape serves only as a search prior."""
        cloud = self.foreground()
        n = self.ground.n
        h = cloud@n+self.ground.h
        height = float(np.percentile(h, 94))
        need(height > 0., "no_height")
        good = (h >= .025*height) & (h <= 1.3*height)
        walls = h[good] < .84*height
        need(walls.sum() >= 40 and good.sum() >= 80, "no_side_support")
        across = panels.unit(np.array([1., 0., 0.])-n[0]*n)
        forward = np.cross(n, across)
        angular = float(np.median(cloud[:, 2])/self.cam["fx"])
        scale = np.median(cloud[:, 2])/self.fb
        scatter = max(2.*angular, .11*scale*np.median(cloud[:, 2]))
        best = None
        for a in np.radians(np.arange(-45., 45., 2.)):
            horiz = np.stack([across*np.cos(a)+forward*np.sin(a),
                              forward*np.cos(a)-across*np.sin(a)])
            footprint = cloud[good]@horiz.T
            low, high = np.percentile(footprint, [2., 98.], axis=0)
            length = high-low
            if min(length) < 10.*angular:
                continue
            nearest = np.where((low+high) > 0., low, high)
            residual = np.min(abs(footprint[walls]-nearest), axis=1)
            merit = np.mean(np.minimum(2., residual/scatter))
            if best is None or merit < best[0]:
                center = .5*(high+low)@horiz+n*(.5*height-self.ground.h)
                best = merit, center, np.vstack([n, horiz]), np.r_[height, length]
        need(best is not None and best[0] <= 1.7, "no_metric_corner")
        pose = projective.Pose(*best[1:], self.cam)
        hd_probe.geometry(dict(corners=pose.points()), self.cam)
        return pose
