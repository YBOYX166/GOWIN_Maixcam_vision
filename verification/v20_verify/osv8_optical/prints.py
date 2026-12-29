"""Pixel-only OSV8 print correspondence advisory for a checked 06/07 set.

Frames 0..3 propose both eye mappings and all test locations. Frames 4..7
can veto them, never choose another mapping. A positive result applies to a
local print only. Identical artwork can occur on different physical objects.
"""
from dataclasses import dataclass
import importlib.util
from itertools import combinations
from pathlib import Path

import cv2 as cv
import numpy as np


# Reuse the existing, pixel-only camera and illumination guards. Do not
# import the recorder, storage, calibration reader or any scoring module.
_source = Path(__file__).resolve().parents[2] / "teammate_field_kit/v20/pose_check.py"
_spec = importlib.util.spec_from_file_location("_osv8_pose_check", _source)
_pose = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_pose)

SIZE = (640, 480)
PAIRS = tuple(combinations((1, 2, 3), 2))
R = 6  # fixed 13 x 13 validation windows


class _Insufficient(Exception):
    pass


def _check(condition, reason):
    if not condition:
        raise _Insufficient(reason)


def _kernel(radius):
    return np.ones((2*radius+1, 2*radius+1), np.uint8)


def _erode(mask, radius):
    return cv.erode(mask, _kernel(radius), borderType=cv.BORDER_CONSTANT, borderValue=0)


def _mean(frames, valid):
    image = ((frames.sum(axis=0, dtype=np.uint16) + 2) // 4).astype(np.uint8)
    image[~valid] = 0
    return image


def _foreground(blank, image, valid, anchors):
    aligned = _pose._alignment(blank, image, anchors)
    _check(aligned is not None, "weak_background")
    matrix, shift, _ = aligned
    _check(np.linalg.norm(shift, axis=1).max() <= 4., "camera_moved")
    change = _pose._difference(blank, image, aligned)
    _check(change is not None, "light_changed")
    usable = valid & cv.warpAffine(valid, matrix, SIZE, flags=cv.INTER_NEAREST)
    change &= usable
    n, labels, stats, _ = cv.connectedComponentsWithStats(change, connectivity=8)
    ids = 1 + np.argsort(stats[1:, cv.CC_STAT_AREA])[::-1]
    _check(n > 1, "no_foreground")
    x, y, w, h, area = map(int, stats[ids[0]])
    _check(min(w, h) >= 32 and area >= max(.002*image.size, .20*w*h), "weak_foreground")
    _check(area <= .65*image.size and (n == 2 or stats[ids[1], 4] < .25*area), "mixed_changes")
    component = (labels == ids[0]).astype(np.uint8)
    _check(not np.any(component & (1-_erode(usable, 3))), "clipped_foreground")
    contours, _ = cv.findContours(component, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    cv.drawContours(component, contours, -1, 1, cv.FILLED)
    interior = _erode(component & usable, 5)
    return interior, (x, y, w, h), matrix, shift


@dataclass(frozen=True, repr=False)
class _View:
    mask: np.ndarray
    bounds: tuple
    background: np.ndarray
    points: np.ndarray
    descriptors: np.ndarray


def _view(image, region):
    mask, bounds, matrix, _ = region
    x, y, w, h = bounds
    sl = np.s_[y:y+h, x:x+w]
    sift = cv.SIFT_create(nfeatures=800, contrastThreshold=.022)
    keys, descriptors = sift.detectAndCompute(image[sl], mask[sl])
    _check(descriptors is not None, "weak_print")
    distance = cv.distanceTransform(mask[sl], cv.DIST_L2, 3)
    # Multiple dominant orientations at the same site count only once.
    chosen = {}
    for i in sorted(range(len(keys)), key=lambda k: -keys[k].response):
        a, b = map(round, keys[i].pt)
        if 0 <= a < w and 0 <= b < h and distance[b, a] >= max(4., 2.*keys[i].size):
            chosen.setdefault((a//3, b//3), i)
    ids = list(chosen.values())
    _check(len(ids) >= 8, "weak_print")
    points = np.float32([keys[k].pt for k in ids]) + np.float32([x, y])
    desc = descriptors[ids]
    desc = np.sqrt(desc / np.maximum(1.e-6, desc.sum(axis=1, keepdims=True)))
    return _View(mask, bounds, matrix, points, desc)


def _mutual(a, b):
    matcher = cv.BFMatcher(cv.NORM_L2)

    def unique(x, y):
        return {p.queryIdx: p.trainIdx for p, q in matcher.knnMatch(x, y, k=2)
                if p.distance < .72*q.distance}

    first = unique(a.descriptors, b.descriptors)
    back = unique(b.descriptors, a.descriptors)
    return {i: j for i, j in first.items() if back.get(j) == i}


def _stop(images, blank, masks, anchors):
    regions = [_foreground(blank[e], images[e], masks[e], anchors[e]) for e in (0, 1)]
    _check(np.linalg.norm(regions[0][3] - regions[1][3], axis=1).max() <= 1.5,
           "background_disagreement")
    left, right = (_view(images[e], regions[e]) for e in (0, 1))
    # Appearance matching precedes the rectified row veto. Horizontal shifts
    # are never converted to depth or constrained by a guessed range.
    stereo = {i: j for i, j in _mutual(left, right).items()
              if abs(left.points[i, 1] - right.points[j, 1]) <= 1.5}
    _check(len(stereo) >= 8, "weak_stereo_print")
    return (left, right), stereo


def _loops(a, b):
    (al, ar), sa = a
    (bl, br), sb = b
    left, right = _mutual(al, bl), _mutual(ar, br)
    links = [(i, j, sa[i], sb[j]) for i, j in left.items()
             if i in sa and j in sb and right.get(sa[i]) == sb[j]]
    _check(len(links) >= 8, "too_few_four_image_loops")
    i, j, k, m = np.asarray(links).T
    return (al.points[i], bl.points[j]), (ar.points[k], br.points[m])


def _project(matrix, points):
    xyz = points @ matrix[:, :2].T + matrix[:, 2]
    _check(np.isfinite(xyz).all() and np.min(np.abs(xyz[:, 2])) > 1.e-6, "invalid_transfer")
    return xyz[:, :2] / xyz[:, 2:]


def _spread(points, bounds):
    x, y, w, h = bounds
    bins = np.floor(4*(points-[x, y])/[w, h]).astype(int)
    cells = np.unique(bins, axis=0)
    hull = cv.convexHull(np.float32(points))
    _check(len(cells) >= 4 and np.all(np.ptp(cells, axis=0) > 0)
           and np.min(np.ptp(points, axis=0)) >= 18.
           and cv.contourArea(hull) >= max(220., .04*w*h), "localized_print")
    return hull


def _ransac(p, q):
    m, keep = cv.findHomography(p, q, cv.RANSAC, 1.8, maxIters=1500, confidence=.995)
    _check(m is not None and keep is not None and np.isfinite(m).all(), "no_plane")
    return keep.ravel() != 0


def _warp(image, matrix, nearest=False):
    mode = cv.INTER_NEAREST if nearest else cv.INTER_LINEAR
    return cv.warpPerspective(image, matrix, SIZE, flags=cv.WARP_INVERSE_MAP | mode)


@dataclass(frozen=True, repr=False)
class _Proposal:
    matrix: np.ndarray
    hull: np.ndarray
    shift: np.ndarray
    centers: tuple
    error: float


def _propose(a, b, p, q, keep, source):
    x, y = p[keep], q[keep]
    hull = _spread(x, a.bounds)
    _spread(y, b.bounds)
    m, _ = cv.findHomography(x, y, 0)
    _check(m is not None and np.isfinite(m).all(), "invalid_transfer")
    z = _project(m, x)
    errors = np.maximum(np.linalg.norm(z-y, axis=1),
                        np.linalg.norm(_project(np.linalg.inv(m), y)-x, axis=1))
    error = float(np.percentile(errors, 90))
    _check(error <= 2., "poor_transfer")
    jac = np.stack([_project(m, x+step)-z for step in np.eye(2)], axis=2)
    scales = np.linalg.svd(jac, compute_uv=False)
    _check(np.all(np.linalg.det(jac) > 0.) and scales.min() >= .33 and scales.max() <= 3.,
           "degenerate_plane")
    translation = np.median(z-x, axis=0)
    motion = np.linalg.norm(z-x-translation, axis=1)
    _check(np.percentile(motion, 90) >= 2., "translation_only")
    # An alternative geometry on this same area is ambiguous. A disjoint
    # second face is allowed and is not used to enlarge this plane.
    remaining = np.array([not ok and cv.pointPolygonTest(hull, tuple(map(float, pt)), False) >= 0
                          for pt, ok in zip(p, keep)])
    if remaining.sum() >= 8:
        alt, ids = cv.findHomography(p[remaining], q[remaining], cv.RANSAC, 1.8, maxIters=500)
        if alt is not None and ids is not None:
            _check(int(ids.sum()) < max(8, .7*len(x)), "competing_plane")

    # Freeze a spatially distributed grid before looking at any held image.
    inside = np.zeros_like(a.mask)
    cv.fillConvexPoly(inside, np.rint(hull).astype(np.int32), 1)
    ok = _erode(inside & a.mask & _warp(b.mask, m, True), R)
    x0, y0, w, h = cv.boundingRect(hull)
    centers = []
    for j in range(y0+R, y0+h-R, max(2*R+1, (h+6)//7)):
        for i in range(x0+R, x0+w-R, max(2*R+1, (w+6)//7)):
            if (ok[j, i] and np.min(np.sum((x-[i, j])**2, axis=1)) >= 9.
                    and source[j-R:j+R+1, i-R:i+R+1].std() >= 4.):
                centers.append((i, j))
    _check(len(centers) >= 4, "small_validation_region")
    return _Proposal(m, hull, translation, tuple(centers), error)


def _discover(a, b, source):
    loops = _loops(a, b)
    keep = _ransac(*loops[0]) & _ransac(*loops[1])
    _check(keep.sum() >= 8, "no_shared_plane")
    models = tuple(_propose(a[0][e], b[0][e], *loops[e], keep, source[e]) for e in (0, 1))
    return models, len(keep), int(keep.sum())


def _band(image):
    f = image.astype(np.float32)
    return cv.GaussianBlur(f, (0, 0), .7) - cv.GaussianBlur(f, (0, 0), 3.)


def _cc(a, b):
    x, y = a - a.mean(), b - b.mean()
    return float(np.sum(x*y) / max(1.e-6, float(np.linalg.norm(x)*np.linalg.norm(y))))


def _search(image, mask):
    ok = _erode(mask, R)
    x, y, w, h = cv.boundingRect(ok)
    _check(w > 0 and h > 0, "small_validation_region")
    return image[y-R:y+h+R, x-R:x+w+R], ok[y:y+h, x:x+w], x, y


def _rival(search, patch, i, j):
    image, mask, x, y = search
    scores = cv.matchTemplate(image, patch, cv.TM_CCOEFF_NORMED)
    scores[mask == 0] = -1.
    scores[max(0, j-y-4):j-y+5, max(0, i-x-4):i-x+5] = -1.
    return float(scores.max())


def _challenge(model, a, b, first, second, empty, initial_a, initial_b):
    # No local re-search or adjustment of the estimated mapping is allowed.
    ma = model.matrix
    fa, fb = _band(first), _band(second)
    warped = _warp(fb, ma)
    earlier_a, earlier_b = _band(initial_a), _warp(_band(initial_b), ma)
    same = _warp(fb, np.vstack((np.column_stack((np.eye(2), model.shift)), [0., 0., 1.])))
    ea = _band(cv.warpAffine(empty, a.background, SIZE))
    eb = _warp(_band(cv.warpAffine(empty, b.background, SIZE)), ma)
    source = _search(fa, a.mask)
    target = _search(warped, _warp(b.mask, ma, True))
    accepted, ambiguous, changed = [], 0, 0
    for i, j in model.centers:
        sl = np.s_[j-R:j+R+1, i-R:i+R+1]
        u, v = fa[sl], warped[sl]
        # A simultaneous print swap in all validation views could otherwise
        # survive a fixed cross-view mapping. No temporal realignment.
        if min(_cc(u, earlier_a[sl]), _cc(v, earlier_b[sl])) < .65:
            changed += 1
            continue
        if min(u.std(), v.std()) < 2.5:
            continue
        score = _cc(u, v)
        if score < .58:
            continue
        # A repeated motif can fit a good homography in both eyes. Require
        # spatial uniqueness in the source and in the registered target.
        if _rival(source, u, i, j) >= .90 or _rival(target, u, i, j) >= score-.08:
            ambiguous += 1
            continue
        negative = max(_cc(u, same[sl]), _cc(u, fb[sl]), _cc(u, ea[sl]),
                       _cc(v, eb[sl]), _cc(u, eb[sl]), _cc(v, ea[sl]))
        if score >= negative + .10:
            accepted.append((i, j))
    _check(changed < .5*len(model.centers), "changed_between_halves")
    _check(ambiguous < max(4, .5*len(model.centers)), "ambiguous_print")
    _check(len(accepted) >= max(4, .45*len(model.centers)), "held_print_not_confirmed")
    _spread(np.float32(accepted), cv.boundingRect(model.hull))
    return len(accepted)


def _cycle(confirmed):
    if len(confirmed) != 3:
        return dict(state="not_tested")
    errors = []
    for e in (0, 1):
        ab, ac, bc = (confirmed[p][e] for p in PAIRS)
        points = np.float64(ab.centers)
        via = _project(ab.matrix, points)
        common = np.array([cv.pointPolygonTest(ac.hull, tuple(map(float, p)), False) >= 0
                           and cv.pointPolygonTest(bc.hull, tuple(map(float, q)), False) >= 0
                           for p, q in zip(points, via)])
        if common.sum() < 4 or np.min(np.ptp(points[common], axis=0)) < 12.:
            return dict(state="no_shared_area")
        residual = _project(ac.matrix, points[common]) - _project(bc.matrix, via[common])
        errors.append(float(np.percentile(np.linalg.norm(residual, axis=1), 90)))
    worst = max(errors)
    return dict(state="consistent" if worst <= 2. else "inconsistent", p90_px=round(worst, 3))


def inspect_prints(rectified, valid):
    """Inspect empty + three stops. Return JSON-safe, non-metric evidence only.

    rectified: read-only uint8 [4,8,2,480,640] in left, right order.
    valid: bool or binary uint8 [2,480,640], excluding remap padding.
    Upstream 07 is responsible for acquisition, source and calibration checks.
    """
    if (not isinstance(rectified, np.ndarray) or rectified.dtype != np.uint8
            or rectified.shape != (4, 8, 2, 480, 640) or rectified.flags.writeable):
        raise ValueError("readonly_four_eight_stereo_vga_uint8_required")
    if (not isinstance(valid, np.ndarray) or valid.shape != (2, 480, 640)
            or valid.dtype not in (np.bool_, np.uint8)
            or (valid.dtype == np.uint8 and not np.isin(valid, (0, 1, 255)).all())):
        raise ValueError("binary_stereo_validity_required")
    valid = valid.astype(bool, copy=False)
    masks = [_erode(np.uint8(m), 5) for m in valid]
    fit = [_mean(group[:4], valid) for group in rectified]
    anchors = [cv.goodFeaturesToTrack(fit[0][e], 400, .015, 9, mask=_erode(masks[e], 9),
                                      blockSize=5) for e in (0, 1)]
    stops, failed, proposals, reports, confirmed = {}, {}, {}, {}, {}
    for i in (1, 2, 3):
        try:
            stops[i] = _stop(fit[i], fit[0], masks, anchors)
        except _Insufficient as exc:
            failed[i] = str(exc)
        except (np.linalg.LinAlgError, cv.error, FloatingPointError):
            failed[i] = "unstable_foreground"
    for pair in PAIRS:
        i, j = pair
        report = reports[pair] = dict(stops=[i, j], supported=False)
        if i in failed or j in failed:
            report["reason"] = failed.get(i) or failed[j]
            continue
        try:
            models, loops, inliers = _discover(stops[i], stops[j], fit[i])
        except _Insufficient as exc:
            report["reason"] = str(exc)
        except (np.linalg.LinAlgError, cv.error, FloatingPointError):
            report["reason"] = "unstable_geometry"
        else:
            proposals[pair] = models
            report.update(four_image_loops=loops, common_inliers=inliers,
                          p90_px=round(max(m.error for m in models), 3))
    if proposals:
        # Cross-split reuse would turn the temporal check into a self-match.
        common = valid[0] & valid[1]
        reused = [any(np.array_equal(x[e][valid[e]], y[e][valid[e]]) for x in group[:4]
                      for y in group[4:] for e in (0, 1))
                  or any(np.array_equal(frame[0][common], frame[1][common]) for frame in group)
                  for group in rectified]
        held = [_mean(group[4:], valid) for group in rectified]
        for (i, j), models in proposals.items():
            report = reports[i, j]
            try:
                _check(not (reused[0] or reused[i] or reused[j]), "reused_exposure")
                counts = [_challenge(models[e], stops[i][0][e], stops[j][0][e],
                                     held[i][e], held[j][e], held[0][e],
                                     fit[i][e], fit[j][e]) for e in (0, 1)]
            except _Insufficient as exc:
                report["reason"] = str(exc)
            except (np.linalg.LinAlgError, cv.error, FloatingPointError):
                report["reason"] = "unstable_challenge"
            else:
                report.update(supported=True, reason="repeatable_local_print",
                              held_tiles_min=min(counts))
                confirmed[i, j] = models
    try:
        closure = _cycle(confirmed)
    except _Insufficient:
        closure = dict(state="unstable_transfer")
    return dict(scope="local_print_only", pairs=list(reports.values()),
                supported_pairs=len(confirmed), cycle=closure, advisory_only=True,
                metric_authorized=False, identity_verified=False, accuracy_verified=False)
