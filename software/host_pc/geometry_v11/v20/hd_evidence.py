"""Native Q6 observations and split-half ground fits for 1280x720.

Only the ground search is decimated. No rescaled disparity, padding,
surrogate focal length or image warp enters the geometric fit.
"""
from types import SimpleNamespace
import zlib

import cv2
import numpy as np

from udp_contest_v9 import DTYPE
from .. import burst, field_support, panels
from ..optics import native, support
from ..panels import need
from ..v19 import burst_fast, support_cold_fast
from .hd_probe import HD, VGA


class Chart(native.Chart):
    """Spatial probes at native HD resolution without dense XYZ arrays."""
    def sample(self, image, x, y, a, eye):
        # The same pinhole projection as field_corner.Chart.project,
        # factoring out the repeated 3-vector work per line/rim probe.
        cam = self.cam
        x, y, a = np.broadcast_arrays(x, y, a)
        z = x * self.u[2] - y * self.n[2] + self.F * self.t[2]
        need(z.size > 0 and np.min(z) > 0., "chart_behind_camera")
        u = x * self.u[0] - y * self.n[0] + self.F * self.t[0] - eye * a
        v = x * self.u[1] - y * self.n[1] + self.F * self.t[1]
        u = (u / z * self.F + (cam["cx"] - eye * cam["d_cx"])).astype("f")
        v = (v / z * cam["fy"] + cam["cy"]).astype("f")
        h, w = image.shape
        valid = (u > 1.) & (u < w - 2.) & (v > 1.) & (v < h - 2.)
        shape = u.shape if u.ndim == 2 else (-1, 1)
        need(max(u.reshape(shape).shape) < 32767, "invalid_probe")
        result = cv2.remap(image, u.reshape(shape), v.reshape(shape), cv2.INTER_LINEAR)
        return result.reshape(valid.shape).astype(float), valid


def validate(frames):
    need(isinstance(frames, (tuple, list, np.ndarray)) and len(frames) == 8 and
         all(type(f) is np.ndarray and f.shape == HD and f.dtype == DTYPE
             and f.flags.c_contiguous and not f.flags.writeable for f in frames),
         "read_only_hd_burst")
    # CRCs are deliberately local. Never publish an image hash through the UI.
    raw = [(f["raw_left"].copy(), f["raw_right"].copy()) for f in frames]
    for side in (0, 1):
        need(len({zlib.crc32(pair[side]) for pair in raw}) == 8, "repeated_eye")
    moving = float(burst.check(raw))
    need(0. <= moving <= 1., "moved_surface")
    return moving


def evidence(frames, trace):
    """Three contiguous 240-row strips per exposure, 307200 samples each.

    burst_fast.evidence (or its scalar equivalent) reduces 8 observations at
    *one* address, with no neighbour access. Only that primitive sees a flat
    array in its legacy shape. All spatial operations use native (y,x).
    """
    height, width = HD
    step = VGA[0] * VGA[1] // width
    med = np.empty((3, height, width), np.uint16)
    pairs = np.empty_like(med, dtype=bool)
    pool = np.empty_like(med, dtype=np.uint8)
    seen = np.empty(HD, bool)
    eyes = np.empty((2, height, width), np.uint8)
    for y0 in range(0, height, step):
        rows = slice(y0, y0 + step)
        strip = tuple(f[rows].reshape(VGA) for f in frames)
        ev = burst_fast.evidence(strip, trace=trace)
        for dest, source in ((med, ev.med), (pool, ev.pool), (pairs, ev.pairs)):
            dest[:, rows] = source.reshape(3, step, width)
        seen[rows] = ev.observed[1].reshape(step, width)
        for eye, src in zip(eyes, ev.eyes, strict=True):
            eye[rows] = src.reshape(step, width)
    return SimpleNamespace(med=med, pairs=pairs, pool=pool, eyes=tuple(eyes),
                           observed=(med[0], seen), items=(frames[7], frames[3], frames[7]))


class _Grid:
    """One original ray per 2x2 grid site; retain the measured disparity unit."""
    score = staticmethod(support_cold_fast.score)

    @staticmethod
    def phase(slot):
        # Separate temporal and subpixel lattice halves. Never average a
        # background ray with a neighbouring foreground depth.
        return ((1, 0), (0, 0), (1, 1))[slot]

    @staticmethod
    def sample(ev, slot, cam):
        y0, x0 = _Grid.phase(slot)
        sparse = SimpleNamespace(med=ev.med[:, y0::2, x0::2], pool=ev.pool[:, y0::2, x0::2],
                                 items=[f[y0::2, x0::2] for f in ev.items])
        # _sample only selects an actual endpoint code per 12x12 grid
        # cell. All ray formation and RANSAC use the original calibration.
        x, y, d, rng = support._sample(sparse, slot, cam)
        return x * 2 + x0, y * 2 + y0, d, rng


def _plane(ev, slot, cam):
    """Native pixel addresses and 24x24 density cells, within the rays ABI."""
    fb = cam["fx"] * cam["baseline_mm"]
    h, w = HD
    plane = support.seed(ev, slot, cam, numeric=_Grid)
    y0, x0 = _Grid.phase(slot)
    q = ev.med[slot, y0::2, x0::2]
    d = q.astype(float) / 64. - cam["d_cx"]
    y, x = np.nonzero(ev.pairs[slot, y0::2, x0::2] & field_support.measurable(d, fb))
    need(len(x) >= 120, "too_few_floor_returns")
    z = d[y, x]
    x, y = x * 2 + x0, y * 2 + y0
    band = np.clip(.013 * z, .12, .50)
    cells = y // 24 * ((w + 23) // 24) + x // 24
    region = .65 + .6 * (y > .55 * h) + .2 * (abs(x - cam["cx"]) > .33 * w)
    rays = panels.rays(np.column_stack([x, y]), cam)
    rows = np.column_stack([rays[:, :2], z, band, cells, region])
    # At most 230400 observed rays in 1620 cells. Never reinterpret a
    # 720p cell number as a VGA cell number in normal_terms.
    for _ in range(8):
        gram, rhs = native.equations(rows, plane)
        need(np.linalg.cond(gram) < 1.e5, "floor_ill_conditioned")
        updated = np.linalg.solve(gram, rhs)
        delta = np.linalg.norm(updated - plane)
        plane = updated
        if delta < 1.e-4:
            break
    norm = np.linalg.norm(plane)
    need(plane[1] > .45 * norm and plane[2] > .04 * norm and abs(plane[0]) < .45 * norm,
         "wall_or_ceiling")
    pred = rays @ plane
    err = z - pred
    keep = (abs(err) < band) & field_support.measurable(pred, fb)
    count = len(np.unique(cells[keep]))
    need(count >= 50 and np.ptp(x[keep]) > .42 * w and np.ptp(y[keep]) > .19 * h
         and len(np.unique(cells[keep & (y > .55 * h)])) >= 30, "partial_floor")
    sigma = max(1. / 64., 1.4826 * float(np.median(abs(err[keep] - np.median(err[keep])))))
    return plane, dict(height_mm=float(fb / norm), down_deg=float(np.degrees(np.arcsin(plane[2] / norm))),
                       normal=(-plane / norm).tolist(), cells=count, sigma_px=sigma)


def floor(ev, cam):
    plane, audit = _plane(ev, 0, cam)
    h, w = HD
    corners = np.array([[x, y] for x in (0., w - 1.) for y in (h / 2., h - 1.)])
    rays = panels.rays(corners, cam)
    test = [float(np.max(abs(rays @ (_plane(ev, i, cam)[0] - plane)))) for i in (1, 2)]
    need(max(test) <= max(.5, 3. * audit["sigma_px"]), "inconsistent_floor")
    chart = Chart((audit["normal"], audit["height_mm"]), cam)
    return chart, dict(audit, split_error_px=test)
