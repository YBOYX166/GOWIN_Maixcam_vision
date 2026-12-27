"""Bind supported image measurements to a common, measured cuboid frame.

Nothing here estimates disparity or dimensions. A footprint hit with a
trusted code is a raw measurement even when it does not fit the carton.
The separate atlas projects only compatible samples onto estimated faces.
Empty cells and faces on the back of the carton stay empty.
"""

from dataclasses import dataclass
import numpy as np

from udp_contest_v9 import reliable
from ...joint import lines
from ...panels import need
from .. import hd_probe
from ..registration.faces import Local

TOL = 0.50  # disparity pixels; visualisation only


@dataclass(frozen=True, repr=False)
class Samples(Local):
    raw: np.ndarray
    object_xyz: np.ndarray
    candidate: np.ndarray
    code: np.ndarray
    intensity: np.ndarray
    face: np.ndarray
    footprint: int
    degrees: float


def align(model, cam):
    """Axes +long, +short, +up. Upright poses must share an open half-plane."""
    checked = hd_probe.geometry(model, cam)
    axes, spans = lines.basis(np.asarray(checked["corners"]))
    long = axes[1 if spans[1] > spans[2] else 2]
    need(abs(long[0]) > 0.05, "end_on_label_ambiguous")
    long = long * np.sign(long[0])
    forward = np.cross(axes[0], long)
    return np.stack([long, forward, axes[0]])


def hit(rays, center, basis, dims):
    """Nearest intersection with a convex solid in calibrated camera space."""
    eye = -np.asarray(center) @ basis.T
    direction = rays @ basis.T
    half = np.array(dims) * 0.5
    with np.errstate(divide="ignore", invalid="ignore"):
        near = (-half - eye) / direction
        far = (half - eye) / direction
    parallel = abs(direction) < 1e-10
    lower = np.where(parallel, -np.inf, np.minimum(near, far))
    upper = np.where(parallel, np.inf, np.maximum(near, far))
    t = lower.max(1)
    mask = (
        np.isfinite(t)
        & (t > 0.0)
        & (t <= upper.min(1))
        & ~np.any(parallel & (abs(eye) > half), axis=1)
    )

    axis = lower.argmax(1)
    face = 2 * axis + (eye[axis] > 0).astype(int)
    return t, mask, face


def scan(model, cam, frame):
    cam = hd_probe.camera(cam, require_hd=True)
    model = hd_probe.geometry(model, cam)
    axes = align(model, cam)
    center = np.asarray(model["xyz"])
    uv = np.array(model["left"])
    x0, y0 = np.floor(uv.min(0)).astype(int)
    x1, y1 = np.ceil(uv.max(0)).astype(int)
    need(0 <= x0 <= x1 < cam["width"] and 0 <= y0 <= y1 < cam["height"], "outside_image")
    yy, xx = np.mgrid[y0 : y1 + 1, x0 : x1 + 1]
    y, x = yy.ravel(), xx.ravel()
    rays = np.column_stack(
        ((x - cam["cx"]) / cam["fx"], (y - cam["cy"]) / cam["fy"], np.ones(len(x)))
    )
    z, inside, face = hit(rays, center, axes, model["dims"])
    q = frame["disp_q"][y, x]
    d = q / 64.0 - cam["d_cx"]
    seen = inside & reliable(q, frame["conf"][y, x]) & (d > 0.0)
    need(seen.sum() > 0, "empty_footprint")
    actual_z = cam["fx"] * cam["baseline_mm"] / d[seen]
    fitted_d = cam["fx"] * cam["baseline_mm"] / z[seen]
    keep = abs(d[seen] - fitted_d) <= TOL
    actual = (rays[seen] * actual_z[:, None] - center) @ axes.T
    fitted = (rays[seen] * z[seen, None] - center) @ axes.T
    return Samples(
        actual,
        fitted,
        keep,
        q[seen],
        frame["left"][y[seen], x[seen]],
        face[seen],
        int(inside.sum()),
        float(np.degrees(np.arctan2(axes[0, 2], axes[0, 0]))),
    )


@dataclass(frozen=True, repr=False)
class Cells(Local):
    dims: np.ndarray
    positions: np.ndarray
    face: np.ndarray
    observations: np.ndarray
    intensity: np.ndarray
    area: np.ndarray
    pitch: float


def raster(samples, dims, pitch):
    """Pool a view once per physical cell. Never interpolate across cells."""
    n = np.maximum(1, np.ceil(np.asarray(dims) / pitch).astype(int))
    size = np.asarray(dims) / n
    panels = []
    for side in range(6):
        normal = side // 2
        u, v = np.delete(np.arange(3), normal)
        cols, rows = n[u], n[v]
        means = []
        areas = []
        for obs in samples:
            take = obs.candidate & (obs.face == side)
            mass = obs.object_xyz[take] + np.array(dims) * 0.5
            pixel = np.clip((mass / size).astype(int), 0, n - 1)
            i = pixel[:, u] + cols * pixel[:, v]
            count = np.bincount(i, minlength=rows * cols)
            total = np.bincount(i, weights=obs.intensity[take], minlength=rows * cols)
            means.append(total / np.maximum(1, count))
            areas.append(count > 0)
        valid = np.sum(areas, axis=0) > 0
        if not valid.any():
            continue
        code = np.arange(rows * cols)[valid]
        weights = np.asarray(areas)[:, valid]
        mask = np.array([1, 2, 4]) @ weights
        tone = np.sum(means, axis=0)[valid] / np.sum(weights, axis=0)
        xyz = np.zeros((len(code), 3))
        xyz[:, normal] = (1 if side % 2 else -1) * dims[normal] * 0.5
        xyz[:, u] = (code % cols + 0.5) * size[u] - 0.5 * dims[u]
        xyz[:, v] = (code // cols + 0.5) * size[v] - 0.5 * dims[v]
        panels.append(
            (
                xyz,
                np.full(len(code), side),
                mask,
                np.rint(tone),
                np.full(len(code), size[u] * size[v]),
            )
        )
    need(panels, "no_supported_cells")
    return Cells(
        np.asarray(dims), *(np.concatenate(row) for row in zip(*panels, strict=True)), float(pitch)
    )


def stats(cells):
    counts = np.array([int(m).bit_count() for m in cells.observations])
    area = float(cells.area.sum())

    by_angle = [float(cells.area[(cells.observations & k) > 0].sum()) for k in [1, 2, 4]]
    return dict(
        cells=len(counts),
        observed_area_mm2=area,
        cell_pitch=cells.pitch,
        angle_area_mm2=by_angle,
        redundant_area_mm2=float(cells.area[counts > 1].sum()),
        gain_pct=100 * (area / max(by_angle) - 1.0),
        faces=np.bincount(cells.face, minlength=6).tolist(),
    )


def merge(models, cam, frames):
    """Run only on the three matched historical poses of an accepted solve."""
    need(len(models) == len(frames) == 3, "three_visits")
    first = models[0]
    for box in models:
        need(
            np.allclose(box["xyz"], first["xyz"], rtol=0, atol=0.01)
            and np.allclose(box["dims"], first["dims"], rtol=0, atol=0.01),
            "unregistered_pivot",
        )
    scans = [scan(box, cam, f) for box, f in zip(models, frames, strict=True)]
    angles = [s.degrees for s in scans]
    need(np.ptp(angles) < 85.0 and min(np.diff(np.sort(angles))) >= 5.0, "unsupported_rotation")
    # Resolution is determined by the nominal optical footprint at the
    # common centre. Do not increase cell density to fill holes.
    pitch = max(0.5, float(first["xyz"][2]) / cam["fx"] * 1.25)
    return scans, raster(scans, first["dims"], pitch)
