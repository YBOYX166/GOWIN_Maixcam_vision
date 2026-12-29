"""Single-eye six-edge observations from a registered empty exposure.

The change mask locates narrow search bands. Each straight line is measured
in the original eye. No second image of the object, calibration, 3-D model
or prescribed orientation is used to complete an unobserved corner.
"""
import cv2 as cv
import numpy as np

if __package__:
    from . import panel_links as panel
else:
    import panel_links as panel

p = panel.p
_check = p._check


def _peaks(images, points, inward, radius):
    """Find the transition from explainable background to replaced texture.

    Probe every half pixel along the inward normal. Fit a local illumination
    gain outside each proposed boundary. Original floor lines have a small
    unexplained derivative, while a new rim has a measured derivative too.
    """
    t = np.arange(-radius-6., radius+5.25, .5)
    coords = np.float32(points[:, None, :] + t[None, :, None]*inward)
    a, b = (cv.remap(im, coords, None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
            for im in images)
    j = np.arange(12, len(t)-10)
    outer = j[:, None]-np.array([10, 8, 6, 4])
    inside = j[:, None]+np.array([3, 5, 7, 9])

    def fit(indices):
        u, v = a[:, indices], b[:, indices]
        gain = np.sum(u*v, axis=2)/np.maximum(1., np.sum(v*v, axis=2))
        gain = np.clip(gain, .35, 1.8)
        rms = np.sqrt(np.mean((u-gain[:, :, None]*v)**2, axis=2))
        return gain, rms

    gain, residual = fit(outer)
    _, replaced = fit(inside)
    da, db = a[:, j+2]-a[:, j-2], gain*(b[:, j+2]-b[:, j-2])
    signal = np.sqrt(abs(da)*abs(da-db))
    # At half coverage the observed derivative still contains half the
    # unoccluded background derivative. Hold its gain fixed over the peak.
    def strength(k):
        return abs(a[:, k+2]-a[:, k-2]-.5*gain*(b[:, k+2]-b[:, k-2]))

    left, mid, right = (strength(j+d) for d in (-1, 0, 1))
    peak = (mid >= left) & (mid > right) & (signal > 3.)
    clarity = signal/(signal+8.) * (.25+.75*replaced/(replaced+3.))
    quality = peak*clarity/(1.+(residual/5.)**2)
    # Clarity saturates once an edge is detectable. Its location precision
    # still depends on the intensity derivative: a broad shadow transition
    # near the coarse hull must not outrank a sharp rim farther inside.
    choice = np.argmax(quality*signal/(1.+(t[j]/radius)**2), axis=1)
    i = np.arange(len(points)), choice
    # Parabolic interpolation of the derivative maximum, in pixel units.
    offset = .25*(right[i]-left[i])/np.maximum(1.e-6, 2.*mid[i]-right[i]-left[i])
    return t[j[choice]] + np.clip(offset, -.25, .25), quality[i]


def _robust(matrix, y, quality):
    weights = quality.copy()
    for width in (2., 1., .6, .45):
        scale = np.sqrt(weights)
        fit, _, rank, _ = np.linalg.lstsq(matrix*scale[:, None], y*scale, rcond=None)
        _check(rank == matrix.shape[1], "rank_deficient_rim")
        error = matrix @ fit-y
        weights = quality/(1.+(error/width)**2)
    return fit, error


def _line(x, y, quality):
    design = np.column_stack((x, np.ones(len(x))))
    line, error = _robust(design, y, quality)
    keep = abs(error) <= 1.5
    _check(keep.sum() >= max(4, .45*len(x)) and np.ptp(x[keep]) >= .55*np.ptp(x),
           "fragmented_rim")
    return line


def _cap(x, y, quality, sign):
    """Locate a change of slope using the observed subpixel support only."""
    _check(len(x) >= 9, "short_rim")
    best = None
    for split in x[3:-3]:
        dx = x-split
        m = np.column_stack((np.ones(len(x)), np.minimum(dx, 0.), np.maximum(dx, 0.)))
        (_, left, right), error = _robust(m, y, quality)
        if sign*(right-left) <= 0.:
            continue
        loss = quality @ np.log1p((error/.6)**2)
        if best is None or loss < best[0]:
            best = loss, split, abs(error) <= 1.5
    _check(best is not None, "no_silhouette_bend")
    _, split, keep = best
    _check(keep.sum() >= max(9, .55*len(x)), "weak_broken_line")
    # Apply the existing minimum bend and fit-error gates on measured sites.
    panel._cap(x[keep], y[keep], sign)
    lines = []
    for region in (x < split, x > split):
        take = keep & region
        _check(take.sum() >= 4, "short_rim")
        slope, intercept = _line(x[take], y[take], quality[take])
        lines.append(np.array([slope, -1., intercept]))
    return lines


def _intersections(lines, extent):
    lines = np.array(lines, dtype=float)
    q = np.cross(lines, np.roll(lines, -1, axis=0))
    _check(np.min(abs(q[:, 2])) > 1.e-5, "parallel_adjacent_edges")
    xy = q[:, :2]/q[:, 2:]
    _check(np.isfinite(xy).all() and cv.isContourConvex(np.float32(xy))
           and cv.contourArea(np.float32(xy), True) > 0.
           and np.max(np.ptp(xy, axis=0)/extent) < 1.2, "invalid_hexagon")
    return xy


def _rough(images, mask, offset):
    ys, xs = np.nonzero(mask)
    _check(len(xs) and min(np.ptp(xs), np.ptp(ys)) >= 24, "small_silhouette")
    xx, yy = np.arange(xs.min(), xs.max()+1), np.arange(ys.min(), ys.max()+1)
    extent = np.array([len(xx), len(yy)])
    radius = min(16, max(6, int(.18*min(extent))))
    sides = []
    # Same envelopes as panel_links._hexagon. Only the search position is
    # quantized. Re-estimate both bends even if the coarse peak was lost.
    for sign, x in ((1, mask[yy].argmax(1)), (-1, mask.shape[1]-1-mask[yy, ::-1].argmax(1))):
        distance = x-x.min() if sign == 1 else x.max()-x
        take = distance <= max(3., .07*np.ptp(xx))
        _check(np.ptp(yy[take]) > .25*np.ptp(yy), "missing_upright")
        points = np.column_stack((x[take], yy[take]))+offset
        delta, quality = _peaks(images, points, np.array([sign, 0.]), radius)
        keep = quality > .05
        _check(keep.sum() >= 5 and np.ptp(points[keep, 1]) > .25*np.ptp(yy), "missing_upright")
        slope, intercept = _line(points[keep, 1], points[keep, 0]+sign*delta[keep], quality[keep])
        _check(abs(slope) < .45, "tilted_silhouette")
        sides.append(np.array([1., -slope, -intercept]))
    margin = max(2, int(.05*len(xx)))
    x = xx[margin:-margin]
    caps = []
    for sign, y in ((1, mask[:, x].argmax(0)), (-1, mask.shape[0]-1-mask[::-1, x].argmax(0))):
        points = np.column_stack((x, y))+offset
        delta, quality = _peaks(images, points, np.array([0., sign]), radius)
        keep = quality > .05
        _check(keep.sum() >= .45*len(x), "unobserved_cap")
        caps.append(_cap(points[keep, 0], points[keep, 1]+sign*delta[keep], quality[keep], sign))
    lines = [sides[0], *caps[0], sides[1], *caps[1][::-1]]
    return _intersections(lines, extent), extent


def _refine(images, a, b):
    """Resample perpendicular to one observed edge, avoiding the junctions."""
    segment = b-a
    length = np.linalg.norm(segment)
    _check(length >= 6., "short_rim")
    tangent = segment/length
    normal = tangent[::-1]*[-1., 1.]
    margin = max(1.5, .07*length)
    t = np.linspace(margin, length-margin, max(6, int(length-2.*margin)))
    points = a+t[:, None]*tangent
    delta, quality = _peaks(images, points, normal, 2)
    take = quality > .05
    _check(take.sum() >= max(4, .45*len(t)) and np.ptp(t[take]) >= .5*np.ptp(t),
           "unobserved_rim")
    slope, intercept = _line(t[take], delta[take], quality[take])
    _check(max(abs(intercept), abs(intercept+length*slope)) <= 2.5, "unstable_rim")
    direction = normal-slope*tangent
    return np.r_[direction, -direction @ a-intercept]


def corners(image, blank, region):
    """Return six full-image subpixel xy observations, or p._Insufficient.

    Supply one rectified mean, its own empty mean and p._foreground result.
    Order: upper left, far roof, upper right, lower right, near foot, lower left.
    """
    try:
        _check(isinstance(image, np.ndarray) and isinstance(blank, np.ndarray)
               and image.shape == blank.shape == p.SIZE[::-1]
               and image.dtype == blank.dtype == np.uint8, "invalid_single_eye")
        mask, offset = panel._boundary(image, blank, region)
        aligned = cv.warpAffine(blank, region[2], p.SIZE, borderMode=cv.BORDER_REPLICATE)
        images = tuple(cv.GaussianBlur(im.astype("f"), (5, 5), .55) for im in (image, aligned))
        xy, extent = _rough(images, mask, offset)
        lines = [_refine(images, xy[i-1], xy[i]) for i in range(6)]
        out = _intersections(lines, extent)
        _check(np.max(np.linalg.norm(out-xy, axis=1)) <= 4., "unstable_intersection")
        _check((out >= 0.).all() and (out < p.SIZE).all(), "clipped_foreground")
        return out
    except (cv.error, np.linalg.LinAlgError, FloatingPointError, TypeError, IndexError,
            ValueError) as exc:
        raise p._Insufficient("unstable_single_eye") from exc
