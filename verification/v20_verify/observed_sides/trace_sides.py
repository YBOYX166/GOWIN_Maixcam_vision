"""Refind a clockwise six-edge silhouette in ONE rectified grayscale image.

The prediction defines sampling coordinates only. No priors, empty image,
disparity, other eye or other time window enter the straight-line fits.
"""
import numpy as np


_GRID = np.arange(-5., 5.01, .5)
_TAPS = np.arange(-8.5, 8.51, .5)  # outer guards measure contrast only


def _need(condition, code):
    if not condition:
        raise ValueError(code)


def _polygon(xy):
    edges = np.roll(xy, -1, axis=0)-xy
    length = np.linalg.norm(edges, axis=1)
    _need(length.min() >= 11., "short_edge")
    unit = edges/length[:, None]
    normal = np.column_stack((-unit[:, 1], unit[:, 0]))
    # Every non-incident vertex must be on the interior side of each line.
    distances = np.sum(normal[:, None]*(xy[None]-xy[:, None]), axis=2)
    adjacent = np.eye(6, dtype=bool)
    _need((distances[~(adjacent | np.roll(adjacent, 1, axis=1))] > 0.).all(),
          "invalid_outline")
    return edges, length, normal


def _profiles(image, start, edge, length, normal):
    trim = np.clip(.15*length, 2., 5.)
    n = min(192, 1+int(length-2.*trim))
    t = np.linspace(trim/length, 1.-trim/length, n)
    xy = start + t[:, None, None]*edge + _TAPS[None, :, None]*normal
    inside = ((xy >= 0.) & (xy < np.asarray(image.shape[::-1])-1)).all(axis=(1, 2))
    _need(inside.sum() >= max(8, .8*n), "clipped_profiles")
    # Bilinear reads are floating point to avoid a second gray quantization.
    x, y = xy[inside].transpose(2, 0, 1)
    i, j = x.astype(np.int32), y.astype(np.int32)
    dx, dy = x-i, y-j
    a = (1.-dx)*image[j, i]+dx*image[j, i+1]
    b = (1.-dx)*image[j+1, i]+dx*image[j+1, i+1]
    return t[inside], (1.-dy)*a+dy*b


def _peaks(samples):
    # Each scanline may change polarity independently. The two derivative
    # widths suppress pixel plateaus. A linear brightness ramp has no peak.
    g = abs(.5*(samples[:, 4:]-samples[:, :-4]) + samples[:, 3:-1]-samples[:, 1:-3])
    left, mid, right = g[:, 4:-6], g[:, 5:-5], g[:, 6:-4]
    maxima = (mid >= left) & (mid > right)
    denom = np.minimum(left+right-2.*mid, -1.e-9)
    pos = _GRID + np.clip(.25*(left-right)/denom, -.25, .25)
    # A real step persists across a wider interval, but most of the change
    # must happen near the center. A broad shadow or a thin stripe fails.
    j = np.arange(7, 28)
    step = samples[:, j+2]-samples[:, j-2]
    polarity = np.sign(step)
    core = abs(step)
    near = polarity*(samples[:, j+4]-samples[:, j-4])
    far = polarity*(samples[:, j+7]-samples[:, j-7])
    rough = np.median(abs(samples[:, 4:]+samples[:, :-4]-2.*samples[:, 2:-2]),
                      axis=1, keepdims=True)
    peaks = maxima & (abs(pos) <= 5.) & (core >= np.maximum(4., 2.*rough))
    sharp = peaks & (near >= np.maximum(5., .7*core)) & (far >= .65*near) & (core >= .43*far)
    return pos, sharp, peaks


def _vote(t, pos, eligible):
    # A compact Hough search over two endpoint offsets. Each ray casts at
    # most one vote per hypothesis, regardless of print contrast or texture.
    rows, cols = np.nonzero(eligible)
    votes = np.zeros_like(pos)
    for offset in range(-2, 3):
        bins = np.clip(cols+offset, 0, len(_GRID)-1)
        weight = 1.-((pos[rows, cols]-_GRID[bins])/1.25)**2
        np.maximum.at(votes, (rows, bins), weight)
    axes = np.arange(len(_GRID))
    expected = ((1.-t)[:, None, None]*axes[None, :, None]+t[:, None, None]*axes)
    bins = np.rint(expected).astype(np.intp)
    score = votes[np.arange(len(t))[:, None, None], bins].sum(axis=0)
    return _GRID[np.array(np.unravel_index(score.argmax(), score.shape))]


def _nearest(pos, eligible, predicted):
    dist = np.where(eligible, abs(pos-predicted[:, None]), np.inf)
    at = np.arange(len(pos)), dist.argmin(axis=1)
    return pos[at], dist[at]


def _line(image, start, edge, length, normal):
    t, samples = _profiles(image, start, edge, length, normal)
    pos, sharp, peaks = _peaks(samples)
    minimum = max(7, .55*len(t))
    _need(sharp.any(axis=1).sum() >= minimum, "weak_edge")
    coeff = _vote(t, pos, sharp)
    design = np.column_stack((1.-t, t))
    # Robust subpixel regression. A missing ray has exactly zero weight.
    for _ in range(5):
        chosen, error = _nearest(pos, sharp, design @ coeff)
        weight = np.maximum(0., 1.-(error/1.35)**2)
        _need((weight > 0.).sum() >= minimum, "incoherent_edge")
        coeff = np.linalg.lstsq(design*weight[:, None], chosen*weight, rcond=None)[0]
    _need(abs(coeff).max() <= 5., "outside_search")
    predicted = design @ coeff
    _, error = _nearest(pos, sharp, predicted)
    ok = error < 1.1
    _need(ok.sum() >= minimum and (t[ok] < .35).sum() >= 2 and (t[ok] > .65).sum() >= 2,
          "partial_edge")
    _need(np.median(error[ok]) <= .45, "scattered_edge")
    # A second coherent track vetoes the fit even if it is weaker, farther
    # from the model or fails the broad step test (e.g. a parallel ink line).
    other = peaks & (abs(pos-predicted[:, None]) > 1.5)
    if other.any(axis=1).sum() >= .4*len(t):
        alternate = design @ _vote(t, pos, other)
        _, err = _nearest(pos, other, alternate)
        rival = t[err < 1.1]
        _need(len(rival) < .4*len(t) or np.ptp(rival) < .45, "ambiguous_edge")
    # Parametric line at the measured offsets. The original segment never
    # contributes a point or a residual. Keep endpoint error for intersections.
    d = edge+(coeff[1]-coeff[0])*normal
    n = np.array([-d[1], d[0]])/np.linalg.norm(d)
    line = np.r_[n, -n @ (start+coeff[0]*normal)]
    sigma2 = max(.2**2, np.mean(error[ok]**2))
    variance = sigma2*np.linalg.inv(design[ok].T @ design[ok]).diagonal()
    return line, variance


def trace(image, expected):
    """Return six measured (x,y) intersections or raise ValueError(reason)."""
    _need(isinstance(image, np.ndarray) and image.shape in ((480, 640), (720, 1280))
          and image.dtype == np.uint8, "invalid_image")
    try:
        xy = np.asarray(expected, dtype=float)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("invalid_vertices") from None
    _need(xy.shape == (6, 2) and np.isfinite(xy).all(), "invalid_vertices")
    _need(((xy >= 0.) & (xy <= np.asarray(image.shape[::-1])-1)).all(), "clipped_outline")
    edges, lengths, normals = _polygon(xy)
    try:
        measured = [_line(image, *args) for args in zip(xy, edges, lengths, normals)]
    except (np.linalg.LinAlgError, FloatingPointError):
        raise ValueError("unstable_line") from None
    lines, var = (np.stack(v) for v in zip(*measured))
    q = np.cross(np.roll(lines, 1, axis=0), lines)
    sine = q[:, 2]
    _need((sine > .12).all(), "parallel_edges")
    _need(((var[:, 0]+np.roll(var[:, 1], 1)) <= (1.5*sine)**2).all(), "unstable_corner")
    result = q[:, :2]/sine[:, None]
    _need(((result >= 0.) & (result <= np.asarray(image.shape[::-1])-1)).all(), "clipped_outline")
    _polygon(result)
    # Intersections must still fall within both sampled normal bands.
    delta = result-xy
    _need(max(abs(np.sum(delta*n, axis=1)).max() for n in (normals, np.roll(normals, 1, axis=0)))
          <= 5., "outside_search")
    return result
