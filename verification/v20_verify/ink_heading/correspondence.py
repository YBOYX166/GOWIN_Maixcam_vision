"""VGA print correspondences, without warping either image to a model.

Corners supply only face masks, up and initial normals. First-half left
images determine the angle. Later left and right images can veto that
estimate, never delete points and refit. The old model itself used all
eight exposures, so the split applies to the new appearance evidence only.
"""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]/"software/host_pc"))
from geometry_v11.v20 import ink_heading as ink


def _need(condition, reason):
    if not condition:
        raise ValueError(reason)


@dataclass(frozen=True, repr=False)
class _Image:
    pixels: np.ndarray
    origin: np.ndarray
    margin: np.ndarray
    xy: np.ndarray
    descriptors: np.ndarray
    probes: np.ndarray


@dataclass(frozen=True, repr=False)
class _Wall:
    axis: int
    side: int
    normal: np.ndarray
    training: _Image
    later: np.ndarray
    right: _Image


@dataclass(frozen=True, repr=False)
class Visit:
    walls: tuple
    cam: dict
    up: np.ndarray
    exposures: frozenset

    def __reduce__(self):
        raise TypeError("local_ink_only")


def _features(image, margin):
    """Unrotated RootSIFT on DoG sites and native corner sites."""
    mask = (margin >= 7.).astype("u1")
    corners = cv2.goodFeaturesToTrack(image, 200, .008, 5., mask=mask, blockSize=3)
    probes = np.empty((0, 2), "f") if corners is None else corners.reshape(-1, 2)
    if len(probes):
        start = probes.copy()
        cv2.cornerSubPix(image, probes, (2, 2), (-1, -1),
                         (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 15, .01))
        probes = probes[np.linalg.norm(probes-start, axis=1) <= 1.5]
    sift = cv2.SIFT_create(nfeatures=320, contrastThreshold=.016)
    sites, occupied = [], set()
    def insert(point, diameter):
        x, y = np.rint(point).astype(int)
        if (x, y) not in occupied and margin[y, x] >= max(7., 5.5*diameter):
            sites.append(cv2.KeyPoint(float(point[0]), float(point[1]), float(diameter), 0.))
            occupied.add((x, y))
    for k in sift.detect(image, mask):
        insert(k.pt, k.size)
    for point in probes:
        insert(point, 2.)
    if not sites:
        return np.empty((0, 2)), np.empty((0, 128), "f"), probes
    sites, raw = sift.compute(image, sites)
    descriptors = np.sqrt(raw/np.maximum(raw.sum(1, keepdims=True), 1.))
    return np.array([p.pt for p in sites]), descriptors, probes


def _crop(frames, field, poly):
    lo = np.maximum(0, np.floor(poly.min(0)).astype(int)-2)
    hi = np.minimum([640, 480], np.ceil(poly.max(0)).astype(int)+3)
    if min(hi-lo) < 16:
        return None
    mask = np.zeros((hi[1]-lo[1], hi[0]-lo[0]), "u1")
    cv2.fillConvexPoly(mask, np.rint((poly-lo)*32.).astype("i"), 1, shift=5)
    mask[[0, -1], :] = mask[:, [0, -1]] = 0
    margin = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    if (margin >= 7.).sum() < 64:
        return None
    def mean(group):
        total = np.zeros(mask.shape, "u2")
        for frame in group:
            total += frame[field][lo[1]:hi[1], lo[0]:hi[0]]
        value = ((total+2)//4).astype("u1")
        value.flags.writeable = False
        return value
    pixels = mean(frames[:4] if field == "left" else frames[4:])
    image = _Image(pixels, lo, margin, *_features(pixels, margin))
    return image, mean(frames[4:]) if field == "left" else None


def prepare(frames, model, cam):
    """Keep anonymous native crops for up to two binocular vertical faces."""
    _need(len(frames) == 8 and all(isinstance(f, np.ndarray) and f.shape == (480, 640)
          and not f.flags.writeable and all(f.dtype.fields and k in f.dtype.fields
          and f.dtype[k] == np.uint8 for k in ("left", "right", "raw_left", "raw_right"))
          for f in frames), "eight_readonly_vga_pairs")
    marks = frozenset(sha256(f[k].tobytes()).digest() for f in frames
                      for k in ("raw_left", "raw_right"))
    _need(len(marks) == 16, "replayed_eye")
    c = {k: float(cam[k]) for k in ("fx", "fy", "cx", "cy", "d_cx", "baseline_mm")}
    _need(np.isfinite(list(c.values())).all() and min(c["fx"], c["fy"], c["baseline_mm"]) > 0,
          "invalid_intrinsics")
    v = np.asarray(model["corners"], float)
    _need(v.shape == (8, 3) and np.isfinite(v).all() and np.all(v[:, 2] > 0), "invalid_model")
    edges = v[[1, 2, 4]] - v[0]
    lengths = np.linalg.norm(edges, axis=1)
    _need(lengths.min() > 0, "collapsed_model")
    axes = edges/lengths[:, None]
    _need(np.allclose(axes @ axes.T, np.eye(3), atol=1.e-4) and
          np.allclose(v, v[0]+((np.arange(8)[:, None] & [1, 2, 4]) > 0) @ edges, atol=.02),
          "invalid_cuboid")
    left = v[:, :2]/v[:, 2, None]*[c["fx"], c["fy"]] + [c["cx"], c["cy"]]
    right = left.copy()
    right[:, 0] -= c["fx"]*c["baseline_mm"]/v[:, 2]+c["d_cx"]
    walls = []
    for axis, bit in ((1, 2), (2, 4)):
        pos = (np.array([[0., 0., 0.], [c["baseline_mm"], 0., 0.]])-v[0]) @ axes[axis]
        if not (np.all(pos < 0) or np.all(pos > lengths[axis])):
            continue
        side, j = int(pos[0] > lengths[axis]), 6 ^ bit
        ids = side*bit + np.array([0, 1, 1+j, j])
        a, b = _crop(frames, "left", left[ids]), _crop(frames, "right", right[ids])
        if a is not None and b is not None:
            walls.append(_Wall(axis, side, axes[axis], a[0], a[1], b[0]))
    return Visit(tuple(walls), c, axes[0], marks)


def _map(xy, h):
    points = xy @ h[:, :2].T + h[:, 2]
    _need(np.isfinite(points).all() and np.all(abs(points[:, 2]) > 1.e-8), "unstable_transfer")
    return points[:, :2]/points[:, 2, None]


def _search(a, b):
    """Image-only search proposals. No geometry-derived transfer or warped pixels."""
    _need(min(len(a.xy), len(b.xy)) >= 8, "few_descriptors")
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    def nearest(u, v):
        pairs = matcher.knnMatch(u.descriptors, v.descriptors, k=2)
        return {(m.queryIdx, m.trainIdx) for m, n in pairs if m.distance < .85*n.distance}
    matches = sorted(nearest(a, b) & {(y, x) for x, y in nearest(b, a)})
    _need(len(matches) >= 8, "few_reciprocal_sites")
    i, j = np.asarray(matches).T
    x, y = a.xy[i], b.xy[j]
    h, mask = cv2.findHomography(x, y, cv2.RANSAC, 1.5, maxIters=2000, confidence=.995)
    _need(h is not None and mask is not None and np.isfinite(h).all(), "no_image_consensus")
    inv = np.linalg.inv(h)
    keep = (mask.ravel() != 0) & (np.linalg.norm(_map(x, h)-y, axis=1) <= 1.5)
    keep &= np.linalg.norm(_map(y, inv)-x, axis=1) <= 1.5
    _need(keep.sum() >= 8 and keep.mean() >= .4, "weak_image_consensus")
    for locations in (x[keep], y[keep]):
        spread = np.linalg.svd(locations-locations.mean(0), compute_uv=False)
        _need(spread[1] > 3.*np.sqrt(len(locations)), "linear_search_sites")
    return h, inv, int(keep.sum())


def _offset(a, b, c):
    return float(np.clip(.5*(c-a)/max(1.e-6, 2*b-a-c), -.5, .5))


def _patch(image, xy):
    return cv2.getRectSubPix(image, (9, 9), tuple(map(float, xy)))


def _inside(image, xy):
    x, y = np.rint(xy).astype(int)
    return 0 <= x < image.pixels.shape[1] and 0 <= y < image.pixels.shape[0] and image.margin[y, x] >= 7.


def _peak(src, dst, xy, guess):
    """Only the raw correlation peak determines the subpixel coordinate."""
    x, y = np.rint(guess).astype(int)
    patch = _patch(src, xy)
    if patch.std() < 3.:
        return None
    cc = cv2.matchTemplate(dst[y-6:y+7, x-6:x+7], patch, cv2.TM_CCOEFF_NORMED)
    j, i = np.unravel_index(cc.argmax(), cc.shape)
    if cc[j, i] < .65 or not (0 < j < 4 and 0 < i < 4):
        return None
    return np.array([x+i-2+_offset(*cc[j, i-1:i+2]), y+j-2+_offset(*cc[j-1:j+2, i])])


def _train(a, b, forward, backward):
    pairs = []
    for src, dst, h, reverse in ((a, b, forward, False), (b, a, backward, True)):
        for point, guess in zip(src.probes, _map(src.probes, h), strict=True):
            if not _inside(src, point) or not _inside(dst, guess):
                continue
            found = _peak(src.pixels, dst.pixels, point, guess)
            if found is None or not _inside(dst, found):
                continue
            back = _peak(dst.pixels, src.pixels, found, point)
            if back is None or np.linalg.norm(back-point) > .6:
                continue
            uv = (found, point) if reverse else (point, found)
            pairs.append((float(np.linalg.norm(back-point)), np.asarray(uv)))
    # A reciprocal repeat cannot add another independent observation.
    selected = np.empty((len(pairs), 2, 2))
    n = 0
    for _, uv in sorted(pairs, key=lambda k: k[0]):
        if np.all(np.sum((selected[:n]-uv)**2, axis=2) >= 25.):
            selected[n] = uv
            n += 1
    _need(n >= 16, "few_native_sites")
    return selected[:n].transpose(1, 0, 2)


def _stereo(wall, xy):
    """Independent late left/right search, without supplied disparity or plane."""
    a, b = wall.training, wall.right
    held = _peak(a.pixels, wall.later, xy, xy)
    if held is None or np.linalg.norm(held-xy) > .7:
        return None
    u, v = held+a.origin-b.origin
    row = int(np.rint(v))
    if not 5 <= row < b.pixels.shape[0]-5:
        return None
    patch = _patch(wall.later, held)
    if patch.std() < 3.:
        return None
    w = b.pixels.shape[1]
    line = cv2.getRectSubPix(b.pixels, (w, 9), ((w-1)*.5, float(v)))
    cc = cv2.matchTemplate(line, patch, cv2.TM_CCOEFF_NORMED).ravel()
    x = np.arange(4, w-4)
    valid = (b.margin[row, x] >= 6.) & (u-x > 0.) & (u-x < 96.)
    if valid.sum() < 5:
        return None
    peak = np.where(valid, cc, -np.inf).argmax()
    if not 0 < peak < len(cc)-1 or not valid[peak-1] or not valid[peak+1]:
        return None
    rivals = valid & (abs(x-x[peak]) >= 3)
    if cc[peak] < .75 or not rivals.any() or cc[rivals].max() >= cc[peak]-.05:
        return None
    return np.array([x[peak]+_offset(*cc[peak-1:peak+2]), v])


def _verify(a, b, x, y):
    try:
        forward, backward, n = _search(a.right, b.right)
    except (ValueError, np.linalg.LinAlgError) as exc:
        raise ValueError("held_right_registration") from exc
    locations, errors = [], []
    for i, (u, v) in enumerate(zip(x, y, strict=True)):
        r, s = _stereo(a, u), _stereo(b, v)
        if r is None or s is None:
            continue
        error = max(np.linalg.norm(_map(r[None], forward)[0]-s),
                    np.linalg.norm(_map(s[None], backward)[0]-r))
        if error <= 1.5:
            locations.append(i)
            errors.append(error)
    _need(len(locations) >= 16 and 2*len(locations) >= len(x), "held_stereo_cycle")
    for z in (x, y):
        sides = z[locations] >= np.median(z, axis=0)
        _need(len(np.unique(sides, axis=0)) == 4, "held_coverage")
    return locations, n, float(np.percentile(errors, 90))


def _solve(first, second, a, b):
    h, inv, count = _search(a.training, b.training)
    x, y = _train(a.training, b.training, h, inv)
    u, v = x+a.training.origin, y+b.training.origin
    # Freeze the fit using every admitted first-half point, before any veto.
    heading = ink.estimate(ink.View(u, first.cam, first.up, a.normal),
                           ink.View(v, second.cam, second.up, b.normal))
    ids, held, p90 = _verify(a, b, x, y)
    checks = dict(seed_inliers=count, train_points=len(x), right_inliers=held,
                  verified_points=len(ids), verified_cycle_p90_px=p90)
    return dict(heading=heading, checks=checks, xy=[u[ids].tolist(), v[ids].tolist()])


def compare(first, second):
    """Direct visible wall pairs only. No choice by size or nominal angle."""
    _need(first.exposures.isdisjoint(second.exposures), "overlapping_visits")
    accepted, rejected = [], []
    for a in first.walls:
        for b in second.walls:
            ids = dict(axes=[a.axis, b.axis], sides=[a.side, b.side])
            try:
                value = _solve(first, second, a, b)
            except (cv2.error, np.linalg.LinAlgError):
                rejected.append(dict(ids, reason="unstable_registration"))
            except ValueError as exc:
                rejected.append(dict(ids, reason=str(exc)[:80]))
            else:
                accepted.append(dict(ids, **value))
    if any(len(set(m["axes"][i] for m in accepted)) != len(accepted) for i in (0, 1)):
        rejected.extend(dict(axes=m["axes"], sides=m["sides"], reason="ambiguous_wall_pair")
                        for m in accepted)
        accepted = []
    return dict(faces=[len(first.walls), len(second.walls)], results=accepted, rejected=rejected,
                advisory_only=True, metric_authorized=False, identity_verified=False,
                accuracy_verified=False)
