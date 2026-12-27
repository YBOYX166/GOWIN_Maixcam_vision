"""Object-space stereo simulator for the V20 metrology interface only.

No saved images, kit dependencies or learned depth. Optical centres intersect
the same world independently. The synthetic sensor emits quantised disparities
from ray intersections with spatial/temporal noise, NOT hardware SGM output.
"""
from dataclasses import dataclass
from itertools import product
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "software" / "host_pc"))
from udp_contest_v9 import DTYPE

B = 30.4
MODES = ("vga", "hd_crop", "hd_wide")
DIMS = {"regular": (315., 137., 166.), "thin": (315., 46., 166.),
        "large": (432., 192., 264.), "pilot": (282., 132., 159.),
        "empty": (315., 137., 166.)}


@dataclass(frozen=True)
class Scene:
    distance: int
    yaw: float
    material: str
    form: str
    seed: int


def matrix(pilot=False):
    if pilot:
        for i, (d, a) in enumerate(((500, 26.), (1200, -38.), (2300, 27.), (2950, 43.))):
            yield Scene(d, a, "print", "pilot", 99010 + i)
        return
    for d in (500, 1000, 2000, 3000):
        forms = ("regular", "thin") + (("large",) if d >= 2000 else ())
        for i, (f, a, m) in enumerate(product(forms, (0., 32.), ("print", "weak"))):
            yield Scene(d, a, m, f, 830000 + 10 * d + i)
        yield Scene(d, 0., "empty", "empty", 85000 + d)


def camera(mode):
    # Same horizontal field + cropped height, or same vertical field + extra
    # width. Sample the 3D world anew for every ray. No resizing of images.
    h, w = (480, 640) if mode == "vga" else (720, 1280)
    zoom = {"vga": 1., "hd_crop": 2., "hd_wide": 1.5}[mode]
    return dict(width=w, height=h, fx=623. * zoom, fy=621. * zoom,
                cx=w * .5 - .5 - zoom, cy=h * .5 - .5 + .25 * zoom,
                d_cx=.125 * zoom, baseline_mm=B)


def placement(scene):
    down = 345. - .5 * DIMS[scene.form][2]
    pitch = np.arcsin(down / scene.distance)
    c, s = np.cos(pitch), np.sin(pitch)
    up = np.array([0., -c, -s])
    right = np.array([1., 0., 0.])
    forward = np.array([0., -s, c])
    center = np.array([.5 * B, 0., float(scene.distance)])
    a = np.deg2rad(scene.yaw)
    axes = np.stack((np.cos(a) * right + np.sin(a) * forward,
                     -np.sin(a) * right + np.cos(a) * forward, up))
    return center, axes, forward


def truth(scene, mode):
    """Generated for post-hoc scoring, never passed to a fitter."""
    cam = camera(mode)
    center, axes, _ = placement(scene)
    dims = DIMS[scene.form]
    rel = (np.arange(8)[:, None] & np.array([2, 4, 1])) > 0
    points = center + ((rel - .5) * dims) @ axes
    uv = points[:, :2] / points[:, 2:] * [cam["fx"], cam["fy"]] + [cam["cx"], cam["cy"]]
    shift = cam["fx"] * B / points[:, 2] + cam["d_cx"]
    other = uv.copy()
    other[:, 0] -= shift
    both = np.vstack((uv, other))
    margin = min(both.min(), (np.array([cam["width"], cam["height"]]) - 1. - both).min())
    return dict(distance=scene.distance, yaw=scene.yaw, material=scene.material,
                form=scene.form, dims=list(dims), mode=mode, seed=scene.seed,
                margin_px=float(margin), max_disp_px=float(shift.max()),
                cropped=bool(margin < 5.), d96_exceeded=bool(shift.max() > 6143. / 64.))


def render(scene, cam, eye):
    center, axes, forward = placement(scene)
    origin = np.array([eye * B, 0., 0.])
    h, w = cam["height"], cam["width"]
    v, u = np.indices((h, w), dtype="f")
    ray = np.stack([(u - cam["cx"] + eye * cam["d_cx"]) / cam["fx"],
                    (v - cam["cy"]) / cam["fy"], np.ones_like(u)], axis=-1)
    ground = 345. / np.maximum(1.e-6, ray @ -axes[2].astype("f"))
    wall = 4950. / np.maximum(1.e-6, ray @ forward.astype("f"))
    depth = np.minimum(ground, wall)
    x = eye * B + depth * ray[..., 0]
    z = depth * (ray @ forward.astype("f"))
    grey = 148. + 13. * np.sin(.052 * x + .013 * z) + 10. * np.cos(.097 * x - .031 * z)
    grey -= 8. * ((x % 343. < 3.) | (z % 366. < 3.))
    grey = np.where(wall < ground, 105. + 14. * np.cos(.044 * x), grey)
    if scene.form != "empty":
        half = .5 * np.asarray(DIMS[scene.form])
        for k, normal in enumerate(axes):
            delta = (origin - center) @ normal
            if abs(delta) <= half[k]:
                continue
            den = ray @ normal.astype("f")
            distance = np.copysign(half[k], delta) - delta
            hit = np.divide(distance, den, out=np.zeros_like(den), where=abs(den) > 1.e-6)
            # Work on strips to bound the number of temporary XYZ vectors.
            for top in range(0, h, 96):
                region = slice(top, top + 96)
                y, x = np.nonzero((hit[region] > 0.) & (hit[region] < depth[region]))
                y += top
                local = ((origin - center) + hit[y, x, None] * ray[y, x]) @ axes.T
                mask = np.all(abs(local) <= half + .001, axis=1)
                y, x = y[mask], x[mask]
                a, b = [j for j in range(3) if j != k]
                s, t = local[mask, a], local[mask, b]
                ink = ((s + 7.) % 38. < 17.) & ((t + 4.) % 16. < 5.)
                contrast = 1. if scene.material == "print" else .06
                grey[y, x] = (68., 118., 207.)[k] + contrast * (13. * np.sin(.35*s + .21*t) - 47. * ink)
                depth[y, x] = hit[y, x]
    return cv2.GaussianBlur(grey.astype("f"), (7, 7), .88), depth.astype("f")


def frames(scene, cam):
    rng = np.random.default_rng(scene.seed)
    left, z = render(scene, cam, 0)
    right, right_z = render(scene, cam, 1)
    shape = left.shape
    h, w = shape
    fb = cam["fx"] * B
    exact = fb / z + cam["d_cx"]
    y, x = np.indices(shape, dtype="i")
    col = np.rint(x - exact).astype("i")
    right_ok = abs(fb / right_z[y, col.clip(0, w - 1)] - fb / z) < .5
    kernel = np.ones((5, 5), np.uint8)
    aperture = cv2.dilate(exact, kernel) - cv2.erode(exact, kernel)
    common = right_ok & (col >= 5) & (x < w - 5) & (y >= 5) & (y < h - 5) & (aperture < 1.)
    gx = cv2.Sobel(left, cv2.CV_32F, 1, 0, scale=.125)
    gy = cv2.Sobel(left, cv2.CV_32F, 0, 1, scale=.125)
    texture = cv2.blur(np.hypot(gx, gy), (9, 9))
    confidence = texture / (texture + 1.1)
    stable = common & (rng.random(shape, dtype="f") < .12 + .77 * confidence)
    # Matched per-pixel noise budget. This is an optical sampling comparison,
    # not an assumption that real HD and VGA sensors have the same SNR.
    bias = cv2.resize(rng.standard_normal((h // 8, w // 8), dtype="f"), (w, h))
    error = rng.normal(0., .02) + bias * (.04 + .08 * (1. - confidence))
    for _ in range(8):
        result = np.empty(shape, DTYPE)
        for key, field in (("left", left), ("right", right)):
            noise = rng.standard_normal(shape, dtype="f") * 1.25
            result[key] = np.clip(np.rint(field + noise), 0, 255).astype("u1")
            result["raw_" + key] = result[key]
        d = exact + error + rng.standard_normal(shape, dtype="f") * (.035 + .065 * (1. - confidence))
        code = np.rint(64. * d)
        keep = (stable & (rng.random(shape, dtype="f") > .035) & (code > 0.) & (code < 6144.)
                & (exact <= 6143. / 64.))
        result["disp_q"] = np.where(keep, code, 0).astype("u2")
        result["conf"] = np.where(keep, 0xc2, 0)
        result.flags.writeable = False
        yield result


def sensors(pilot=False):
    for scene in matrix(pilot):
        for mode in MODES:
            cam = camera(mode)
            yield tuple(frames(scene, cam)), dict(cam)
