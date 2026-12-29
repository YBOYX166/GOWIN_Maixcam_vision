"""Pixel-only print diagnostics using the six silhouette edges of a prism.

The outline supplies search coordinates only. Every reported match is a
measured four-image track. A complete panel hypothesis, including all
validation tiles, is frozen before the second half of any burst is read.
"""
from dataclasses import dataclass, replace
from itertools import product
from hashlib import sha256

import cv2 as cv
import numpy as np

if __package__:
    from . import affine_loops as affine, prints as p
else:
    import affine_loops as affine
    import prints as p

_FAIL = (p._Insufficient, np.linalg.LinAlgError, cv.error, FloatingPointError)
_check = p._check
# Outer vertices: upper left, far roof, upper right, lower right, near
# foot, lower left. The last row is the unmeasured near roof junction.
_CUBE = np.float64([[1, 0, 1, 1], [1, 1, 1, 1], [0, 1, 1, 1], [0, 1, 0, 1],
                    [0, 0, 0, 1], [1, 0, 0, 1], [0, 0, 1, 1]])
_SIDES = np.array([[0, 6, 4, 5], [6, 2, 3, 4]])


def _boundary(image, blank, region):
    """Suppress cast shadows: a locally dimmed floor retains its texture."""
    interior, (x, y, w, h), background, _ = region
    sl = np.s_[y:y+h, x:x+w]
    a = image[sl].astype("f")
    b = cv.warpAffine(blank, background, p.SIZE)[sl].astype("f")
    gain = cv.GaussianBlur(a, (0, 0), 2.)/np.maximum(1., cv.GaussianBlur(b, (0, 0), 2.))
    power = cv.boxFilter((a-b*np.clip(gain, .45, 1.55))**2, -1, (5, 5))
    allowed = cv.dilate(interior[sl], p._kernel(5))
    core = cv.morphologyEx(allowed & np.uint8(power > 2.**2), cv.MORPH_CLOSE, p._kernel(2))
    contours, _ = cv.findContours(core, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    _check(contours, "no_replaced_surface")
    contour = max(contours, key=cv.contourArea)
    _check(cv.contourArea(contour) >= .45*allowed.sum(), "weak_replaced_surface")
    polygon = cv.convexHull(contour)
    mask = cv.fillConvexPoly(np.zeros_like(core), polygon, 1)
    return p._erode(mask, 1), np.array([x, y])


def _cap(x, y, sign):
    """Fit two continuous lines to the upper or lower envelope."""
    best = None
    for split in x[3:-3]:
        dx = x-split
        m = np.column_stack((np.ones(len(x)), np.minimum(dx, 0.), np.maximum(dx, 0.)))
        c, left, right = np.linalg.lstsq(m, y, rcond=None)[0]
        if sign*(right-left) <= 0.:
            continue
        loss = np.sum((m @ [c, left, right]-y)**2)
        if best is None or loss < best[0]:
            best = loss, split, c, left, right
    _check(best is not None, "no_silhouette_bend")
    loss, split, c, left, right = best
    bend = abs(right-left)*(split-x[0])*(x[-1]-split)/(x[-1]-x[0])
    _check(bend > max(1.5, 2.*np.sqrt(loss/len(x))), "unresolved_silhouette_bend")
    return [np.array([s, -1., c-s*split]) for s in (left, right)]


def _hexagon(mask):
    ys, xs = np.nonzero(mask)
    _check(len(xs) and min(np.ptp(xs), np.ptp(ys)) >= 24, "small_silhouette")
    xx = np.arange(xs.min(), xs.max()+1)
    yy = np.arange(ys.min(), ys.max()+1)
    sides = []
    for x in (mask[yy].argmax(1), mask.shape[1]-1-mask[yy, ::-1].argmax(1)):
        # Only the outer near-vertical run belongs to this line.
        distance = x-x.min() if not sides else x.max()-x
        take = distance <= max(3., .07*np.ptp(xx))
        _check(np.ptp(yy[take]) > .25*np.ptp(yy), "missing_upright")
        m = np.column_stack((yy[take], np.ones(take.sum())))
        slope, offset = np.linalg.lstsq(m, x[take], rcond=None)[0]
        _check(abs(slope) < .45, "tilted_silhouette")
        sides.append(np.array([1., -slope, -offset]))
    margin = max(2, int(.05*len(xx)))
    x = xx[margin:-margin]
    top = _cap(x, mask[:, x].argmax(0), 1.)
    bottom = _cap(x, mask.shape[0]-1-mask[::-1, x].argmax(0), -1.)
    lines = np.array([sides[0], *top, sides[1], *bottom[::-1]])
    q = np.cross(lines, np.roll(lines, -1, axis=0))
    _check(np.min(abs(q[:, 2])) > 1.e-5, "parallel_adjacent_edges")
    xy = q[:, :2]/q[:, 2:]
    _check(cv.isContourConvex(np.float32(xy)) and np.max(np.ptp(xy, axis=0)
           /[len(xx), len(yy)]) < 1.2, "invalid_hexagon")
    return xy


def _walls(left, right):
    """Linear stereo projective fit, with a shared row and denominator.

    Use arbitrary unit cube axes as a projective basis. No equal physical
    edge lengths are implied. The vertex at the two walls' seam is derived
    by opposite-edge concurrence, never by matching ink or reading depth.
    """
    span = np.max(np.ptp(left, axis=0))
    _check(np.median(left[:, 0]-right[:, 0]) > 0. and
           np.max(abs(left[:, 1]-right[:, 1])) < max(4., .08*span), "eye_order_or_silhouette")
    v = np.column_stack((left[:, 0], right[:, 0], .5*(left[:, 1]+right[:, 1])))
    origin = v.mean(axis=0)
    v = (v-origin)/span
    x = _CUBE[:6]
    system = np.column_stack((np.kron(np.eye(3), x), -v.T.reshape(-1, 1)*np.tile(x[:, :3], (3, 1))))
    coeff, _, rank, _ = np.linalg.lstsq(system, v.T.ravel(), rcond=None)
    z = 1.+_CUBE[:, :3] @ coeff[12:]
    _check(rank == 15 and z.min() > .2 and z.max() < 5., "ambiguous_shell")
    fit = (_CUBE @ coeff[:12].reshape(3, 4).T)/z[:, None]*span+origin
    projected = np.stack((fit[:, [0, 2]], fit[:, [1, 2]]))
    error = np.linalg.norm(projected[:, :6]-np.stack((left, right)), axis=2)
    _check(np.percentile(error, 90) <= max(3., .05*span)
           and np.all(fit[:, 0] > fit[:, 1]), "incompatible_shell")
    return projected[:, _SIDES]


@dataclass(frozen=True, repr=False)
class _Stop:
    quads: np.ndarray
    background: tuple
    corners: tuple


def _mask_rim(image, blank, region):
    mask, offset = _boundary(image, blank, region)
    return _hexagon(mask)+offset


def _stop(images, blank, masks, anchors, rim):
    regions = [p._foreground(blank[e], images[e], masks[e], anchors[e]) for e in (0, 1)]
    _check(np.max(np.linalg.norm(regions[0][3]-regions[1][3], axis=1)) <= 1.5,
           "background_disagreement")
    outlines = tuple(rim(images[e], blank[e], region) for e, region in enumerate(regions))
    return _Stop(_walls(*outlines), tuple(r[2] for r in regions), outlines)


def _maps(quads):
    widths, heights = [], []
    for q in quads:
        _check(cv.isContourConvex(np.float32(q)) and cv.contourArea(np.float32(q), True) > 0.,
               "hidden_wall")
        widths.append(min(np.diff(q[[0, 1], 0])[0], q[2, 0]-q[3, 0]))
        heights.append(min(q[3, 1]-q[0, 1], q[2, 1]-q[1, 1]))
    w, h = int(min(widths)), int(min(heights))
    _check(min(w, h) >= 18 and max(widths)/w <= 3. and max(heights)/h <= 3.,
           "foreshortened_panel")
    w, h = min(w, 192), min(h, 192)
    corners = np.float32([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]])
    matrices = [cv.getPerspectiveTransform(corners, np.float32(q)) for q in quads]
    blur = [(sx/w, sy/h) for sx, sy in zip(widths, heights, strict=True)]
    return (w, h), matrices, blur


def _sample(image, matrix, size, blur):
    # Match the optical bandwidth to the least resolved view before sampling.
    sx, sy = (.7*np.sqrt(max(.1, r*r-1.)) for r in blur)
    image = cv.GaussianBlur(image, (0, 0), sx, sigmaY=sy)
    return cv.warpPerspective(image, matrix, size, flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP)


def _flow(a, b, xy):
    # A whole-interior correlation initializes the four directed LK searches.
    h, w = a.shape
    k = max(3, min(w, h)//8)
    score = cv.matchTemplate(p._band(b), p._band(a)[k:-k, k:-k], cv.TM_CCOEFF_NORMED)
    offset = np.float32(cv.minMaxLoc(score)[3])-k
    opt = dict(winSize=(11, 11), maxLevel=1, flags=cv.OPTFLOW_USE_INITIAL_FLOW,
               criteria=(cv.TERM_CRITERIA_COUNT | cv.TERM_CRITERIA_EPS, 24, .01))
    dest, found, _ = cv.calcOpticalFlowPyrLK(a, b, xy, xy+offset, **opt)
    back, returned, _ = cv.calcOpticalFlowPyrLK(b, a, dest, xy.copy(), **opt)
    ok = (found & returned).ravel() != 0
    ok &= np.linalg.norm(back-xy, axis=1) <= .8
    ok &= ((dest >= 2.) & (dest < [w-2, h-2])).all(axis=1)
    return dest, ok


def _loops(crops, maps):
    # Columns throughout are A-left, B-left, A-right, B-right.
    al, bl, ar, br = crops
    mask = np.zeros_like(al)
    mask[3:-3, 3:-3] = 1
    sites = cv.goodFeaturesToTrack(al, 240, .015, 3., mask=mask, blockSize=3)
    _check(sites is not None and len(sites) >= 8, "weak_panel_features")
    u = sites[:, 0].copy()
    v, a = _flow(al, bl, u)
    w, b = _flow(al, ar, u)
    q, c = _flow(bl, br, v)
    r, d = _flow(ar, br, w)
    ok = a & b & c & d & (np.linalg.norm(q-r, axis=1) <= .8)
    _check(ok.sum() >= 8, "too_few_panel_loops")
    rows = np.stack([p._project(m, pt[ok]) for m, pt in
                     zip(maps, (u, v, w, (q+r)*.5), strict=True)], axis=1)
    disparity = rows[:, :2]-rows[:, 2:]
    keep = (disparity[:, :, 0] > 0.).all(1) & (abs(disparity[:, :, 1]) <= 1.5).all(1)
    rows = affine._unique([rows[keep]])
    _check(len(rows) >= 8, "weak_native_panel_loops")
    return rows


def _fit(rows, quads):
    keep = p._ransac(rows[:, 0], rows[:, 1]) & p._ransac(rows[:, 2], rows[:, 3])
    _check(keep.sum() >= 8, "no_shared_panel")
    rows = rows[keep]
    models = []
    for k in (0, 2):
        # Each column is a strided N x 2 view into four-image coordinates.
        # OpenCV's convexHull requires a contiguous array of point pairs.
        x, y = (np.ascontiguousarray(rows[:, j], dtype=np.float32) for j in (k, k+1))
        h, _ = cv.findHomography(x, y, 0)
        _check(h is not None, "no_panel_transfer")
        z = p._project(h, x)
        err = np.maximum(np.linalg.norm(z-y, axis=1),
                         np.linalg.norm(p._project(np.linalg.inv(h), y)-x, axis=1))
        score = float(np.percentile(err, 90))
        _check(score <= 2., "poor_transfer")
        delta = np.median(z-x, axis=0)
        _check(np.percentile(np.linalg.norm(z-x-delta, axis=1), 90) >= 2., "translation_only")
        jac = np.stack([p._project(h, x+step)-z for step in np.eye(2)], axis=2)
        sv = np.linalg.svd(jac, compute_uv=False)
        _check(np.all(np.linalg.det(jac) > 0.) and sv.min() >= .33 and sv.max() <= 3.,
               "degenerate_panel")
        extent = np.ptp(quads[k], axis=0)
        _check(cv.contourArea(cv.convexHull(x)) >= .1*np.prod(extent),
               "localized_panel")
        # Extrapolation to corresponding physical rims is a veto, never a
        # source of extra inliers in the printed-pixel fit.
        distance = np.linalg.norm(p._project(h, quads[k])-quads[k+1], axis=1)
        _check(np.median(distance) <= max(5., .12*max(extent)), "rim_transfer_conflict")
        models.append(p._Proposal(h, cv.convexHull(np.float32(quads[k])), delta, (), score))
    affine._closure(rows, models)
    return rows, tuple(models)


def _tiles(size, bands, legal):
    w, h = size
    tw, th = (max(5, min(13, (d-6)//3)) for d in size)
    tiles = []
    for y in np.linspace(3, h-th-3, min(6, (h-6)//th), dtype=int):
        for x in np.linspace(3, w-tw-3, min(6, (w-6)//tw), dtype=int):
            sl = np.s_[y:y+th, x:x+tw]
            if legal[sl].all() and min(a[sl].std() for a in bands) >= 2.5:
                tiles.append((int(x), int(y), tw, th))
    _check(len(tiles) >= 4, "small_panel_validation")
    return tuple(tiles)


def _unique(a, b, tiles, margin):
    """Compare the same tile constellation at every coherent alternative shift.

    A single repeated character is allowed. A displaced group explaining
    the same distributed ink at nearly the same score is not.
    """
    h, w = a.shape
    count = np.zeros((2*h-1, 2*w-1), np.int16)
    gain = np.zeros_like(count, np.float32)
    for x, y, tw, th in tiles:
        score = cv.matchTemplate(b, a[y:y+th, x:x+tw], cv.TM_CCOEFF_NORMED)
        i, j = w-1-x, h-1-y
        sl = np.s_[j:j+score.shape[0], i:i+score.shape[1]]
        count[sl] += 1
        gain[sl] += score[y, x]-score
    count[h-5:h+4, w-5:w+4] = 0
    rival = count >= max(4, .35*len(tiles))
    _check(not np.any(rival & (gain < margin*count)), "repeating_panel")


@dataclass(frozen=True, repr=False)
class _Plan:
    faces: tuple
    size: tuple
    maps: tuple
    blur: tuple
    models: tuple
    rows: np.ndarray
    loops: int
    tiles: tuple
    initial: tuple
    proven: frozenset = frozenset()


def _bands(images, maps, size, blur):
    return tuple(p._band(_sample(im, m, size, s))
                 for im, m, s in zip(images, maps, blur, strict=True))


def _discover(images, stops, faces):
    quads = [stops[i].quads[e, faces[i]] for e in (0, 1) for i in (0, 1)]
    size, maps, blur = _maps(quads)
    crops = [_sample(im, m, size, s) for im, m, s in zip(images, maps, blur, strict=True)]
    rows = _loops(crops, maps)
    loops = len(rows)
    rows, models = _fit(rows, quads)
    stereo = affine._stereo_plane(rows[:, 0], rows[:, 2])
    maps[2] = stereo @ maps[0]
    for e in (0, 1):
        maps[2*e+1] = models[e].matrix @ maps[2*e]
    legal = np.ones(size[::-1], np.uint8)
    for q, m in zip(quads, maps, strict=True):
        mask = cv.fillConvexPoly(np.zeros(images[0].shape, np.uint8), np.rint(q).astype("i"), 1)
        legal &= cv.warpPerspective(p._erode(mask, 1), m, size,
                                    flags=cv.INTER_NEAREST | cv.WARP_INVERSE_MAP)
    bands = _bands(images, maps, size, blur)
    tiles = _tiles(size, bands, legal)
    xy = np.array([[x+.5*w, y+.5*h] for x, y, w, h in tiles])
    fixed = tuple(p._Proposal(m.matrix, m.hull, m.shift,
                              tuple(map(tuple, p._project(maps[2*e], xy))), m.error)
                  for e, m in enumerate(models))
    return _Plan(faces, size, tuple(maps), tuple(blur), fixed, rows, loops, tiles, bands)


def _check_panel(plan, images, empty, held):
    bands = _bands(images, plan.maps, plan.size, plan.blur) if held else plan.initial
    blank = _bands(empty, plan.maps, plan.size, plan.blur)
    shifted = []
    for e, model in enumerate(plan.models):
        k = 2*e
        move = np.eye(3)
        move[:2, 2] = model.shift
        shifted.append(p._band(_sample(images[k+1], move @ plan.maps[k], plan.size, plan.blur[k])))
    strong, scores, negatives = [], [], []
    for tile in plan.tiles:
        if held and tile not in plan.proven:
            continue
        x, y, tw, th = tile
        sl = np.s_[y:y+th, x:x+tw]
        block = [b[sl] for b in bands]
        if held and min(p._cc(u, b[sl]) for u, b in zip(block, plan.initial, strict=True)) < .65:
            continue
        links = ((0, 1), (2, 3), (0, 2), (1, 3))
        score = min(p._cc(block[i], block[j]) for i, j in links)
        if score >= .58 and min(u.std() for u in block) >= 2.5:
            strong.append(tile)
            scores.append(score)
            negatives.append([p._cc(u, b[sl]) for u, b in zip(block, blank, strict=True)]
                             +[p._cc(block[2*e], shifted[e][sl]) for e in (0, 1)])
    reason = "held_panel_not_confirmed" if held else "weak_panel_agreement"
    _check(len(strong) >= max(4, .45*len(plan.tiles)), reason)
    span = np.ptp(np.asarray(strong)[:, :2], axis=0)
    _check(np.all(span >= .25*np.array(plan.size)), "localized_panel_agreement")
    mean = float(np.mean(scores))
    _check(mean >= .10+np.max(np.mean(negatives, axis=0)), "background_or_translation")
    for k in (0, 2):
        _unique(bands[k], bands[k], strong, .10)
        _unique(bands[k+1], bands[k+1], strong, .10)
        _unique(bands[k], bands[k+1], strong, .08)
        _unique(bands[k+1], bands[k], strong, .08)
    return frozenset(strong), mean


def _inputs(frames, pair, stops):
    images, empty = [], []
    for e in (0, 1):
        for i in pair:
            images.append(frames[i][e])
            empty.append(cv.warpAffine(frames[0][e], stops[i].background[e], p.SIZE))
    return images, empty


def _fingerprints(group, common):
    """Only after discovery. Neither eye, frame nor visit may be copied."""
    return frozenset(sha256(plane[common]).digest() for frame in group for plane in frame)


def _visible_transfer(plan, tiles):
    """Limit cross-pair extrapolation to the patch centres still supported."""
    order = [q for q in plan.tiles if q in plan.proven]
    out = []
    for model in plan.models:
        passed = tuple(pt for pt, q in zip(model.centers, order, strict=True) if q in tiles)
        _check(len(passed) >= 4, "small_panel_validation")
        hull = cv.convexHull(np.array(passed, np.float32))
        _check(cv.contourArea(hull) > 0., "localized_panel_agreement")
        out.append(replace(model, centers=passed, hull=hull))
    return tuple(out)


def _coherent(choices):
    """Resolve the common panel using only discovery frames, before any veto.

    A second supported face on a box may be used in all three comparisons.
    Never substitute a different mate for a feature on the winning face.
    """
    primary = {pair: options[0][1] for pair, options in choices.items()}
    if len(primary) != 3:
        return primary
    pools = []
    for pair in p.PAIRS:
        winner = primary[pair]
        pools.append([(cost, m) for cost, m in choices[pair]
                      if m is winner or all(l != r for l, r in zip(m.faces, winner.faces))])
    best, score = primary, (-1., -1.)
    for hypothesis in product(*pools):
        ranks, ordered = zip(*hypothesis)
        ab, ac, bc = (m.faces for m in ordered)
        if ab[0] != ac[0] or ab[1] != bc[0] or ac[1] != bc[1]:
            continue
        selected = dict(zip(p.PAIRS, ordered))
        try:
            closure = p._cycle({k: _visible_transfer(v, v.proven) for k, v in selected.items()})
        except _FAIL:
            continue
        evidence = (min(ranks), sum(ranks))
        if closure["state"] == "consistent" and score < evidence:
            best, score = selected, evidence
    return best


def inspect_matches(rectified, valid):
    """Return (print report, confirmed native four-image correspondences).

    Each value in the separate in-memory dictionary has faces=(slotA,slotB)
    and points[N,4,2] in AL,BL,AR,BR order. Slots are left/right silhouette
    positions only. Points come exclusively from the discovery exposures.
    """
    report, matches, _ = inspect_outline(rectified, valid, coherent=False)
    return report, matches


def inspect_outline(rectified, valid, *, rim=_mask_rim, coherent=True):
    """Also return the independent, unadjusted six-point observations."""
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
    stops, failed, reports, pools = {}, {}, {}, {}
    for i in (1, 2, 3):
        try:
            stops[i] = _stop(fit[i], fit[0], masks, anchors, rim)
        except _FAIL as exc:
            failed[i] = str(exc) if isinstance(exc, p._Insufficient) else "unstable_silhouette"
    for pair in p.PAIRS:
        i, j = pair
        report = reports[pair] = dict(stops=[i, j], supported=False)
        if i in failed or j in failed:
            report["reason"] = failed.get(i) or failed[j]
            continue
        images, empty = _inputs(fit, pair, stops)
        choices, rejected = [], []
        for faces in product((0, 1), repeat=2):
            try:
                plan = _discover(images, (stops[i], stops[j]), faces)
                proven, score = _check_panel(plan, images, empty, False)
                models = tuple(replace(m, centers=tuple(
                    xy for tile, xy in zip(plan.tiles, m.centers, strict=True) if tile in proven))
                    for m in plan.models)
                choices.append((len(proven)*score, replace(plan, models=models, proven=proven)))
            except _FAIL as exc:
                rejected.append(str(exc) if isinstance(exc, p._Insufficient) else "unstable_panel")
        if not choices:
            # A wrong cross-wall comparison often fails immediately. Report
            # the most informative veto reached by any direct hypothesis.
            stages = ("weak_panel_features", "too_few_panel_loops", "weak_native_panel_loops",
                      "no_shared_panel", "localized_panel", "rim_transfer_conflict",
                      "small_panel_validation", "weak_panel_agreement", "localized_panel_agreement",
                      "translation_only", "background_or_translation", "repeating_panel")
            inferred = next((x for x in reversed(stages) if x in rejected), rejected[0])
            report["reason"] = "unstable_panel" if "unstable_panel" in rejected else inferred
            continue
        choices.sort(key=lambda t: -t[0])
        quality, plan = choices[0]
        if any(q >= .9*quality and any(u == v for u, v in zip(other.faces, plan.faces))
               for q, other in choices[1:]):
            report["reason"] = "competing_panel"
            continue
        pools[pair] = choices

    plans = _coherent(pools) if coherent else {pair: opts[0][1] for pair, opts in pools.items()}
    for pair, plan in plans.items():
        report = reports[pair]
        report.update(four_image_loops=plan.loops, common_inliers=len(plan.rows),
                      p90_px=round(max(m.error for m in plan.models), 3))

    confirmed, matches = {}, {}
    if plans:
        # No fitting, reselection of a wall or changes to test locations below.
        common = valid[0] & valid[1]
        marks = [_fingerprints(g, common) for g in rectified]
        held = [p._mean(group[4:], valid) for group in rectified]
        for pair, plan in plans.items():
            report = reports[pair]
            try:
                _check(len(marks[0] | marks[pair[0]] | marks[pair[1]]) == 48,
                       "reused_exposure")
                accepted, _ = _check_panel(plan, *_inputs(held, pair, stops), True)
                transfer = _visible_transfer(plan, accepted) if coherent else plan.models
            except _FAIL as exc:
                report["reason"] = str(exc) if isinstance(exc, p._Insufficient) else "unstable_challenge"
                continue
            report.update(supported=True, reason="repeatable_local_print", held_tiles_min=len(accepted))
            confirmed[pair] = transfer
            points = np.frombuffer(plan.rows.tobytes(), dtype=plan.rows.dtype).reshape(plan.rows.shape)
            matches[pair] = dict(faces=plan.faces, points=points)
    try:
        cycle = p._cycle(confirmed)
        if len(confirmed) == 3:
            if coherent and cycle["state"] == "consistent":
                before = p._cycle({k: _visible_transfer(v, v.proven) for k, v in plans.items()})
                if before["state"] != "consistent":
                    cycle = before
            ab, ac, bc = (plans[k].faces for k in p.PAIRS)
            if ab[0] != ac[0] or ab[1] != bc[0] or ac[1] != bc[1]:
                cycle = dict(state="no_shared_area")
    except _FAIL:
        cycle = dict(state="unstable_transfer")
    report = dict(scope="local_print_only", pairs=list(reports.values()),
                  supported_pairs=len(confirmed), cycle=cycle, advisory_only=True,
                  metric_authorized=False, identity_verified=False, accuracy_verified=False)
    return report, matches, {i: stop.corners for i, stop in stops.items()}


def inspect_panels(rectified, valid):
    """Same JSON-only advisory interface as prints.inspect_prints."""
    return inspect_matches(rectified, valid)[0]
