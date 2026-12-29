"""Discovery-only affine views for the OSV8 local print advisory.

All matches, geometric errors and validation patches live on the native
rectified grids. A virtual camera supplies descriptors only. No dimensional
model, pose ordering assumption or recognition of a physical item is used.
"""
from dataclasses import replace
from itertools import product

import cv2 as cv
import numpy as np

if __package__:
    from . import prints as p
else:
    import prints as p


_NUMERIC = (cv.error, np.linalg.LinAlgError, FloatingPointError)
_REJECT = (p._Insufficient,) + _NUMERIC
# Directions are symmetric: compress either stop, never both at once.
# Isotropic enlargement improves sampling of small ink strokes in SIFT.
_BANK = tuple((2.**(-i/2.), slope) for i in range(4)
              for slope in (0., -.2, .2) if i or slope)
_NEIGHBORS = tuple(product((-1, 0, 1), repeat=2))


def _ordered(views, stereo):
    left, right = views
    positive = {i: j for i, j in stereo.items()
                if left.points[i, 0] > right.points[j, 0]
                and abs(left.points[i, 1]-right.points[j, 1]) <= 1.5}
    p._check(len(positive) >= 8 and len(positive)*2 > len(stereo), "weak_or_reversed_stereo")
    return views, positive


def _virtual(image, view, scale, slope):
    """Sample a cropped virtual view and undo its affine map at each key."""
    x, y, w, h = view.bounds
    sl = np.s_[y:y+h, x:x+w]
    linear = 1.5*np.array([[scale, 0.], [slope, 1.]])
    limits = np.array([[0, 0], [0, h-1], [w-1, 0], [w-1, h-1]]) @ linear.T
    offset = 4.-limits.min(axis=0)
    transform = np.column_stack((linear, offset))
    size = tuple(map(int, np.ceil(np.ptp(limits, axis=0))+9))
    source = image[sl]
    if linear[0, 0] < 1.:
        sigma = .8*np.sqrt(linear[0, 0]**-2-1.)
        source = cv.sepFilter2D(source, -1, cv.getGaussianKernel(9, sigma), np.ones(1))
    crop = cv.warpAffine(source, transform, size, borderMode=cv.BORDER_REFLECT_101)
    mask = cv.warpAffine(view.mask[sl], transform, size, flags=cv.INTER_NEAREST)
    found = p._view(crop, (mask, (0, 0, *size), view.background, None))
    points = (found.points-offset) @ np.linalg.inv(linear).T
    u, v = np.rint(points).astype(int).T
    good = (u >= 0) & (v >= 0) & (u < w) & (v < h)
    inside = p._erode(view.mask[sl], 4)
    good[good] = inside[v[good], u[good]] != 0
    p._check(good.sum() >= 8, "weak_print")
    return replace(view, points=np.float32(points[good]+[x, y]),
                   descriptors=found.descriptors[good])


def _variant(images, stop, scale, slope):
    views = tuple(_virtual(images[e], stop[0][e], scale, slope) for e in (0, 1))
    # Vertical shear is an artificial row shift. Apply the same epipolar
    # test as prints._stop only after returning to the measured pixel grid.
    matched = {i: j for i, j in p._mutual(*views).items()
               if abs(views[0].points[i, 1]-views[1].points[j, 1]) <= 1.5}
    return _ordered(views, matched)


def _links(a, b):
    """One bank entry contributes complete loops only, never orphan edges.

    The >=8 test is on unique native loops pooled across descriptor views.
    The four mutual descriptor tests are exactly those in prints._loops.
    """
    (al, ar), sa = a
    (bl, br), sb = b
    left, right = p._mutual(al, bl), p._mutual(ar, br)
    links = [(al.points[i], bl.points[j], ar.points[sa[i]], br.points[sb[j]])
             for i, j in left.items() if i in sa and j in sb and right.get(sa[i]) == sb[j]]
    return np.asarray(links, np.float32).reshape(-1, 4, 2)


def _unique(groups):
    """Collapse repeat detections in all four images. Keep an actual observation.

    Count agreement across different affine views to resolve conflicting
    assignments. A site in any eye can be consumed by at most one loop.
    """
    rows, votes, lookup = [], [], {}
    for batch in groups:
        seen = set()
        for row in batch:
            u, v = np.floor(row[0]/3.).astype(int)
            matches = (k for du, dv in _NEIGHBORS for k in lookup.get((u+du, v+dv), ())
                       if np.max(np.sum((rows[k]-row)**2, axis=1)) < 9.)
            k = next(matches, None)
            if k is None:
                k = len(rows)
                lookup.setdefault((u, v), []).append(k)
                rows.append(row)
                votes.append(0)
            if k not in seen:
                votes[k] += 1
                seen.add(k)

    def priority(i):
        y = rows[i][:, 1]
        return -votes[i], max(abs(y[0]-y[2]), abs(y[1]-y[3])), i

    taken, keep = {}, []
    for k in sorted(range(len(rows)), key=priority):
        row = rows[k]
        cells = np.floor(row/3.).astype(int)
        if any((e, u, v) in taken or any(
                (e, u+du, v+dv) in taken
                and np.sum((taken[e, u+du, v+dv]-row[e])**2) < 9.
                for du, dv in _NEIGHBORS) for e, (u, v) in enumerate(cells)):
            continue
        keep.append(row)
        for e, (u, v) in enumerate(cells):
            taken[e, u, v] = row[e]
    return np.asarray(keep, np.float32).reshape(-1, 4, 2)


def _planes(rows):
    """Peel separate faces. Either eye may seed, the other must corroborate."""
    seen = set()
    for eye in (0, 2):
        ids = np.arange(len(rows))
        for _ in range(3):
            if len(ids) < 8:
                break
            try:
                inside = p._ransac(rows[ids, eye], rows[ids, eye+1])
            except _REJECT:
                break
            face, ids = ids[inside], ids[~inside]
            if len(face) < 8:
                break
            try:
                other = p._ransac(rows[face, 2-eye], rows[face, 3-eye])
            except _REJECT:
                continue
            face = face[other]
            if len(face) >= 8 and tuple(face) not in seen:
                seen.add(tuple(face))
                keep = np.zeros(len(rows), bool)
                keep[face] = True
                yield keep


def _stereo_plane(left, right):
    # A plane induces an affine horizontal displacement in a rectified
    # stereo pair. Fit the horizontal coordinate only, preserving the row.
    x = np.column_stack((left, np.ones(len(left))))
    line, _, rank, _ = np.linalg.lstsq(x, right[:, 0], rcond=None)
    p._check(rank == 3 and line[0] > 0. and (left[:, 0] > right[:, 0]).all()
             and np.max(abs(left[:, 1]-right[:, 1])) <= 1.5
             and np.percentile(abs(x @ line-right[:, 0]), 90) <= 1.8,
             "nonplanar_stereo")
    return np.vstack((line, [0., 1., 0.], [0., 0., 1.]))


def _closure(rows, models):
    """Test independent temporal homographies against both stereo maps."""
    al, bl, ar, br = rows.transpose(1, 0, 2)
    sa, sb = _stereo_plane(al, ar), _stereo_plane(bl, br)
    hl, hr = (m.matrix for m in models)
    for xy, direct, via in ((al, sb @ hl, hr @ sa),
                            (bl, sa @ np.linalg.inv(hl), np.linalg.inv(hr) @ sb)):
        diff = p._project(direct, xy) - p._project(via, xy)
        p._check(np.percentile(np.linalg.norm(diff, axis=1), 90) <= 2.,
                 "inconsistent_stereo_transfer")


def _area(models):
    # Do not reserve a plane whose entire test grid would already fail
    # the unchanged final challenge spread requirement.
    hulls = [p._spread(np.float32(m.centers), cv.boundingRect(m.hull)) for m in models]
    return min(cv.contourArea(h) for h in hulls)


def _discover(a, b, images, groups):
    rows = _unique(groups)
    p._check(len(rows) >= 8, "too_few_four_image_loops")
    best, result, failure = None, None, "no_shared_plane"
    for keep in _planes(rows):
        try:
            # Retain ALL remaining sites in the competing-plane veto.
            models = tuple(p._propose(a[0][e], b[0][e], rows[:, 2*e],
                                      rows[:, 2*e+1], keep, images[e]) for e in (0, 1))
            _closure(rows[keep], models)
            merit = (_area(models), int(keep.sum()), -max(m.error for m in models))
        except p._Insufficient as exc:
            failure = str(exc)
            continue
        except _NUMERIC:
            failure = "unstable_geometry"
            continue
        if best is None or merit > best:
            best, result = merit, (models, len(rows), int(keep.sum()))
    p._check(result is not None, failure)
    return result


def _grow(stops, fit, groups):
    """Stream one virtual stereo crop at a time, storing only its pixel links."""
    for k in sorted({v for pair in groups for v in pair}):
        for scale, slope in _BANK:
            try:
                variant = _variant(fit[k], stops[k], scale, slope)
            except _REJECT:
                continue
            for (i, j), batches in groups.items():
                if k in (i, j):
                    a, b = (variant, stops[j]) if k == i else (stops[i], variant)
                    batches.append(_links(a, b))


def _reserve(report, proposals, pair, result):
    models, loops, count = result
    proposals[pair] = models
    report.update(four_image_loops=loops, common_inliers=count,
                  p90_px=round(max(m.error for m in models), 3))


def inspect_affine(rectified, valid):
    """Inspect read-only empty + three eight-frame stereo bursts. Advisory only."""
    if (not isinstance(rectified, np.ndarray) or rectified.dtype != np.uint8
            or rectified.shape != (4, 8, 2, 480, 640) or rectified.flags.writeable):
        raise ValueError("readonly_four_eight_stereo_vga_uint8_required")
    if (not isinstance(valid, np.ndarray) or valid.shape != (2, 480, 640)
            or valid.dtype not in (np.bool_, np.uint8)
            or (valid.dtype == np.uint8 and not np.isin(valid, (0, 1, 255)).all())):
        raise ValueError("binary_stereo_validity_required")
    valid = valid.astype(bool, copy=False)
    masks = [p._erode(np.uint8(m), 5) for m in valid]
    fit = [p._mean(group[:4], valid) for group in rectified]
    anchors = [cv.goodFeaturesToTrack(fit[0][e], 400, .015, 9, mask=p._erode(masks[e], 9),
                                      blockSize=5) for e in (0, 1)]
    stops, failed, reports, proposals, groups = {}, {}, {}, {}, {}
    for i in (1, 2, 3):
        try:
            stops[i] = _ordered(*p._stop(fit[i], fit[0], masks, anchors))
        except p._Insufficient as exc:
            failed[i] = str(exc)
        except _NUMERIC:
            failed[i] = "unstable_foreground"

    for pair in p.PAIRS:
        i, j = pair
        report = reports[pair] = dict(stops=[i, j], supported=False)
        if i in failed or j in failed:
            report["reason"] = failed.get(i) or failed[j]
            continue
        a, b = stops[i], stops[j]
        try:
            native = p._discover(a, b, fit[i])
            _area(native[0])
        except p._Insufficient as exc:
            if str(exc) in ("translation_only", "competing_plane"):
                report["reason"] = str(exc)
            else:
                groups[pair] = [_links(a, b)]
        except _NUMERIC:
            report["reason"] = "unstable_geometry"
        else:
            _reserve(report, proposals, pair, native)
    _grow(stops, fit, groups)
    for (i, j), batches in groups.items():
        report = reports[i, j]
        try:
            result = _discover(stops[i], stops[j], fit[i], batches)
        except p._Insufficient as exc:
            report["reason"] = str(exc)
        except _NUMERIC:
            report["reason"] = "unstable_geometry"
        else:
            _reserve(report, proposals, (i, j), result)

    # Freeze exactly one model pair per stop pair before inspecting ANY
    # held pixel. A failed challenge cannot trigger another affine search.
    confirmed = {}
    if proposals:
        common = valid[0] & valid[1]
        reused = [any(np.array_equal(x[e][valid[e]], y[e][valid[e]]) for x in group[:4]
                      for y in group[4:] for e in (0, 1))
                  or any(np.array_equal(frame[0][common], frame[1][common]) for frame in group)
                  for group in rectified]
        held = [p._mean(group[4:], valid) for group in rectified]
        for (i, j), models in proposals.items():
            report = reports[i, j]
            try:
                p._check(not (reused[0] or reused[i] or reused[j]), "reused_exposure")
                counts = [p._challenge(models[e], stops[i][0][e], stops[j][0][e],
                                       held[i][e], held[j][e], held[0][e],
                                       fit[i][e], fit[j][e]) for e in (0, 1)]
            except p._Insufficient as exc:
                report["reason"] = str(exc)
            except _NUMERIC:
                report["reason"] = "unstable_challenge"
            else:
                report.update(supported=True, reason="repeatable_local_print",
                              held_tiles_min=min(counts))
                confirmed[i, j] = models
    try:
        cycle = p._cycle(confirmed)
    except _REJECT:
        cycle = dict(state="unstable_transfer")
    return dict(scope="local_print_only", pairs=list(reports.values()),
                supported_pairs=len(confirmed), cycle=cycle, advisory_only=True,
                metric_authorized=False, identity_verified=False, accuracy_verified=False)
