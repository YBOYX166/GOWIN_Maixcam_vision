"""Two previously unrendered optical setups. Only used by the generator/scorer.

The projected grid belongs to a synthetic calibration, and the rays here to
the distinct physical camera parameters of that experiment. There is no
input disparity texture, inverse remap, object crop or prior depth image.
"""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Pose:
    tag: int
    target_mm: int
    lengths: tuple
    height: float
    pitch: float
    left_mm: float
    rotation: float
    empty: bool = False


def script():
    # Each station has its own background, a single carton with constant
    # print, three orientations, one negative control and no repeated pose.
    for number, (distance, sizes, h, tilt, x, sign) in enumerate(
        (
            (2000, (397.0, 178.0, 235.0), 405.0, 11.0, -61.0, -1.0),
            (3000, (452.0, 213.0, 314.0), 470.0, 8.0, 75.0, 1.0),
        )
    ):
        for turn in (17.0, 42.0, 68.0, None):
            yield Pose(number, distance, sizes, h, tilt, x, (turn or 0.0) * sign, turn is None)


def placement(item, midpoint):
    pitch, angle = np.radians([item.pitch, item.rotation])
    side = np.array([1.0, 0.0, 0.0])
    forward = np.array([0.0, -np.sin(pitch), np.cos(pitch)])
    up = np.cross(side, forward)
    down = item.height - 0.5 * item.lengths[2]
    fwd = np.sqrt(item.target_mm**2 - down**2 - item.left_mm**2)
    center = midpoint + item.left_mm * side + fwd * forward - down * up
    axes = np.array(
        [
            np.cos(angle) * side + np.sin(angle) * forward,
            -np.sin(angle) * side + np.cos(angle) * forward,
            up,
        ]
    )
    return center, axes, forward


def maps(seed):
    """Multi-scale matte print fixed in the carton frame, in millimetres."""
    rng = np.random.default_rng(32728 + seed)
    maps = []
    for i, base in enumerate((87.0, 163.0, 197.0)):
        canvas = np.full((512, 512), base, "f")
        canvas += cv2.resize(rng.normal(0.0, 8.0, (165, 165)).astype("f"), (512, 512))
        canvas += cv2.resize(rng.normal(0.0, 5.0, (43, 43)).astype("f"), (512, 512))
        change = -1 if i else 1
        for y in range(48, 480, 28):
            # Mimic groups of letters separated by vertical spaces.
            for x in range(39, 492, 13):
                if rng.uniform() > 0.30:
                    w, h = rng.integers(3, 10), rng.integers(4, 17)
                    canvas[y : y + h, x : x + w] += change * rng.uniform(29.0, 71.0)
        maps.append(canvas)
    return maps


def strip(item, eye, center, axes, forward, ray, textures, midpoint):
    ref = eye.c - midpoint
    u = axes[2]
    denom = ray @ -u
    ground = (item.height + ref @ u) / np.maximum(1.0e-6, denom)
    far = (4900.0 - ref @ forward) / np.maximum(1.0e-6, ray @ forward)
    depth = np.minimum(ground, far)
    x = ref[0] + depth * ray[..., 0]
    z = ref @ forward + depth * (ray @ forward)
    y = ref @ u + depth * (ray @ u)
    s = np.where(ground < far, z, y)
    # A non-planar intensity field on two planar supports. Invalid range at
    # an untextured patch is preferable to a supplied disparity prior.
    sample = (
        11.0 * np.cos(0.059 * x + 0.011 * s)
        + 9.0 * np.sin(0.032 * x - 0.097 * s)
        + 10.0 * np.sin(0.144 * x - 0.015 * s)
        + 6.0 * np.cos(0.232 * x + 0.106 * s)
    )
    seam = ((x + 78.0) % 427.0 < 3.0) | ((s + 33.0) % 322.0 < 3.0)
    floor = 151.0 + sample - 22.0 * seam
    wall = 117.0 + sample * 0.67
    intensity = np.where(ground < far, floor, wall)
    if item.empty:
        return intensity
    half = np.asarray(item.lengths) * 0.5
    origin = (eye.c - center) @ axes.T
    dr = ray @ axes.T
    for k in range(3):
        if abs(origin[k]) <= half[k]:
            continue
        den = dr[:, :, k]
        value = np.copysign(half[k], origin[k]) - origin[k]
        hit = np.divide(value, den, out=np.zeros_like(den), where=abs(den) > 1.0e-8)
        iy, ix = np.nonzero((hit > 0.0) & (hit < depth))
        pos = origin + dr[iy, ix] * hit[iy, ix, None]
        inside = (np.abs(pos) <= half + 0.0001).all(1)
        iy, ix, local = iy[inside], ix[inside], pos[inside]
        if not len(ix):
            continue
        a, b = [j for j in range(3) if j != k]
        uv = (local[:, [a, b]] + 255.5).astype(np.float32)
        # Keep cv2's coordinate matrix below the signed-16-bit row limit.
        tex = np.concatenate(
            [
                cv2.remap(textures[k], part[None], None, cv2.INTER_LINEAR)[0]
                for part in np.array_split(uv, 1 + len(uv) // 16000)
            ]
        )
        distance = half[a] - np.abs(local[:, a])
        tex -= np.where((distance > 9.0) & (distance < 13.0), 34.0, 0.0).astype("f")
        intensity[iy, ix] = tex
        depth[iy, ix] = hit[iy, ix]
    return intensity


def radiance(item, eyes):
    """Four subpixel rays per pixel per eye, followed by independent defocus."""
    midpoint = (eyes[0].c + eyes[1].c) * 0.5
    center, axes, forward = placement(item, midpoint)
    textures = maps(item.tag)
    pair = np.zeros((720, 1280, 2), np.float32)
    for idx, eye in enumerate(eyes):
        for start in range(0, 720, 48):
            stop = min(start + 48, 720)
            v, x = np.mgrid[start:stop, :1280]
            for sx, sy in ((-0.25, -0.25), (0.25, -0.25), (0.25, 0.25), (-0.25, 0.25)):
                ray = eye.unit_z(np.stack((x + sx, v + sy), -1))
                ray = np.concatenate((ray, np.ones_like(ray[:, :, :1])), axis=-1)
                pair[start:stop, :, idx] += (
                    strip(item, eye, center, axes, forward, ray, textures, midpoint) * 0.25
                )
        pair[:, :, idx] = cv2.GaussianBlur(pair[:, :, idx], (7, 7), 0.70 + 0.10 * idx)
    return pair


def video(item, eyes, nonce):
    pair = radiance(item, eyes)
    rng = np.random.default_rng(54217 + nonce)
    fixed = rng.standard_normal((1, 1280, 2), dtype="f") * 0.75
    for _ in range(11):
        im = (
            pair * [1.0, 0.968]
            + [0.0, 3.0]
            + fixed
            + rng.standard_normal(pair.shape, dtype="f") * 1.8
        )
        yield np.rint(im).clip(0, 255).astype("u1")
