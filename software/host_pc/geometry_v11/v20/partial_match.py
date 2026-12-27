"""RAM-only reciprocal recognition of the printed face of an upright parcel.

Only the first-half left camera nominates a warp. A second-half right-camera
match can disprove it but cannot recenter it. Equal artwork alone does not
prove physical identity, so the caller must also bind one object session.
"""
from dataclasses import dataclass
import cv2
import numpy as np

from .. import measure, panels
from ..joint import lines
from ..panels import need
from ..v19 import discover_planes as planes
from . import hd_walls
from .hd_probe import HD

SIZE = 80
PAD = np.array([42, 12])
INNER = np.s_[9:-9, 9:-9]
SQUARE = np.float32([[0., 0.], [1., 0.], [1., 1.], [0., 1.]]) * (SIZE - 1)


class Private:
    def __reduce__(self):
        raise TypeError("ephemeral_observations_only")


@dataclass(frozen=True, repr=False)
class Mark(Private):
    fields: tuple
    initial: np.ndarray


@dataclass(frozen=True, repr=False)
class Plane(Private):
    points: np.ndarray
    up: np.ndarray
    foot: np.ndarray
    tangent: np.ndarray
    inward: np.ndarray


@dataclass(frozen=True, repr=False)
class Match(Private):
    points: np.ndarray
    score: float
    left: float
    right: float
    reciprocal: float


def eyes(frames):
    return tuple(sum(f[key].astype("f") for f in part) * .25
                 for part, key in ((frames[:4], "left"), (frames[4:], "right")))


def _field(image, uv, margin):
    transform = cv2.getPerspectiveTransform(np.float32(uv), np.float32(SQUARE + margin))
    shape = tuple(map(int, SIZE + 2 * margin))
    patch = cv2.warpPerspective(image, transform, shape, flags=cv2.INTER_LINEAR)
    band = cv2.GaussianBlur(patch, (0, 0), 1.) - cv2.GaussianBlur(patch, (0, 0), 4.)
    return band / np.sqrt(cv2.GaussianBlur(band * band, (0, 0), 3.5) + 16.)


def canonical(images, vertices, cam):
    """Order each common face by gravity, then image right, then depth.

    Binary bits 1,2,4 are up, right along the shared face and away from
    it. Neither wall selection nor correspondence compares measured sizes.
    """
    for high, k in np.argwhere(lines.facing(vertices, cam)):
        if k == 0:
            continue
        bit = int(lines.BITS[k])
        cross = 6 ^ bit
        ids = int(high) * bit + np.array([1, cross + 1, cross, 0])
        uv = lines.projection(vertices[ids], cam)
        if cv2.contourArea(np.float32(uv[0]), oriented=True) < 0.:
            ids = ids[[1, 0, 3, 2]]
            uv = uv[:, [1, 0, 3, 2]]
        if (np.linalg.norm(uv - np.roll(uv, 1, axis=1), axis=2).min() < 18.
                or min(cv2.contourArea(np.float32(u), oriented=True) for u in uv) < 900.):
            continue
        fields = tuple(_field(im, q, np.array([0, 0])) for im, q in zip(images, uv, strict=True))
        if min(float(m[INNER].std()) for m in fields) < .28:
            continue
        near = ids[[3, 0, 2, 1]]
        points = vertices[np.r_[near, near ^ bit]]
        axes, span = lines.basis(points)
        if np.linalg.det(axes) > .99:
            yield Mark(fields, span), points


def surfaces(ev, chart):
    """Fit candidate wall planes from current Q6 before inspecting a gallery."""
    cam = chart.cam
    hd = ev.observed[0].shape == HD
    uv, rays, d = (hd_walls if hd else planes).tiles(ev, cam)
    fb = cam["fx"] * cam["baseline_mm"]
    up = chart.n
    valid = (rays @ up + chart.h * d / fb) * cam["fy"] > 5.
    uv, rays, d = uv[valid], rays[valid], d[valid]
    for ids in planes.candidates(uv // 2 if hd else uv, rays, d):
        try:
            wall = planes.confirm(ids, uv, rays, d, ev, cam)
            need(abs(wall.normal @ up) <= .25, "tilted_wall")
            tangent = panels.unit(np.cross(wall.normal, up))
            basis = np.array([tangent, np.cross(up, tangent)])
            design = rays[ids] @ basis.T
            weights = np.ones(len(ids))
            for _ in range(4):
                x, _, rank, _ = np.linalg.lstsq(design * weights[:, None], d[ids] * weights,
                                                rcond=None)
                need(rank == 2, "singular_wall")
                err = design @ x - d[ids]
                weights = 1. / np.hypot(1., err / .18)
            n = panels.unit(x @ basis)
            t = panels.unit(np.cross(n, up))
            need(np.median(abs(err)) <= .22 and t[0] >= .35, "unresolved_wall")
            foot = n * (fb / np.linalg.norm(x)) - up * chart.h + t * np.median(wall.xyz @ t)
            yield Plane(wall.xyz, up, foot, t, n)
        except measure.NUMERIC:
            continue


def ncc(a, b):
    if min(a.size, b.size) < 40 or min(a.std(), b.std()) < .22:
        return 0.
    x, y = (a - a.mean()).ravel(), (b - b.mean()).ravel()
    return float((x @ y) / np.sqrt((x @ x) * (y @ y)))


def _peak(region, template):
    scores = cv2.matchTemplate(region, template, cv2.TM_CCOEFF_NORMED)
    y, x = np.unravel_index(int(scores.argmax()), scores.shape)
    if not 0 < x < scores.shape[1] - 1 or not 0 < y < scores.shape[0] - 1:
        return None
    peak = float(scores[y, x])

    def refine(lo, hi):
        return float(.5 * (hi - lo) / max(1.e-6, 2. * peak - lo - hi))

    dx = refine(scores[y, x - 1], scores[y, x + 1])
    dy = refine(scores[y - 1, x], scores[y + 1, x])
    rows, cols = np.ogrid[:scores.shape[0], :scores.shape[1]]
    rival = scores[(rows - y)**2 + (cols - x)**2 > 8**2].max()
    shift = np.array([x + dx, y + dy]) - .5 * (np.array(scores.shape[::-1]) - 1.)
    return peak, shift, float(peak - rival)


def align(mark, plane, images, cam):
    """A photometric pose initializer only. No dimensions are published here."""
    up = plane.up
    best = None
    for angle in np.deg2rad((0., -4., 4., -8., 8., -12., 12.)):
        t = plane.tangent * np.cos(angle) + plane.inward * np.sin(angle)
        n = np.cross(up, t)
        p = plane.foot + n * np.median((plane.points - plane.foot) @ n)
        axes = np.stack((up, t, n))
        pts = p + ((lines.COEFFICIENTS - [0., .5, 0.]) * mark.initial) @ axes
        if pts[:, 2].min() <= 60.:
            continue
        uv = lines.projection(pts[[1, 3, 2, 0]], cam)[0]
        if (np.ptp(uv[:, 0]) < 18. or np.ptp(uv[:, 1]) < 20. or
                cv2.contourArea(uv.astype("f"), oriented=True) < 720.):
            continue
        result = _peak(_field(images[0], uv, PAD), mark.fields[0][INNER])
        if result is not None and (best is None or result[0] > best[0]):
            best = (*result, p, axes, pts)
    need(best is not None, "incompatible_projection")
    score, shift, margin, p, axes, pts = best
    need(score > .58 and margin > .10, "weak_or_repeated_print")
    step = (axes[1] * shift[0] * mark.initial[1] - up * shift[1] * mark.initial[0]) / (SIZE - 1)
    uv = lines.projection(pts[[1, 3, 2, 0]] + step, cam)
    need(np.all(uv > 3.) and np.all(uv < np.array(images[0].shape[::-1]) - 4.), "clipped_print")
    need(abs((p + step - plane.foot) @ up) < .009 * p[2] + 3., "ground_gap")
    # A separate exposure half and camera verify the complete mapping both
    # ways. Neither eye's alternate optimum changes the pose initializer.
    field = _field(images[1], uv[1], PAD)
    query = field[PAD[1]:PAD[1] + SIZE, PAD[0]:PAD[0] + SIZE]
    sample, anchor = query[INNER], mark.fields[1][INNER]
    other = ncc(sample, anchor)
    need(other > .55, "other_eye_print")
    strong = [ncc(a, b) for k in (0, 1) for a, b in
              zip(np.split(sample, 2, axis=k), np.split(anchor, 2, axis=k), strict=True)]
    need(sum(value > .45 for value in strong) >= 3, "local_mark_only")
    forward = _peak(field, anchor)
    reverse = _peak(mark.fields[1], sample)
    need(forward is not None and reverse is not None and
         max(np.linalg.norm(forward[1]), np.linalg.norm(reverse[1])) < 3. and
         np.linalg.norm(forward[1] + reverse[1]) < 2. and min(forward[2], reverse[2]) > .08,
         "nonreciprocal_print")
    return Match(pts + step, min(score, other), score, other, reverse[0])
