"""Single-eye, background-conditioned silhouette fit on OSV8 STILL exposures.

The coarse change hull supplies sampling strips only. A candidate line has
to explain a *whole strip* by changing from the registered background to a
foreground with unknown radiance. No per-ray winner or edge polarity, other
eye, box pose, optical calibration or range estimate enters this fit.
"""
import cv2 as cv
import numpy as np

if __package__:
    from . import panel_links as panel
else:
    import panel_links as panel


class Unobserved(panel.p._Insufficient, ValueError):
    """Compatible with both the panel matcher's veto and a numerical caller."""


def _need(test, reason):
    if not test:
        raise Unobserved(reason)


# Five-pixel foreground erosion and one additional hull erosion. The guards
# outside the search interval are never used as candidate edge locations.
_RADIUS = 6
_STEPS = np.arange(-_RADIUS, _RADIUS+.25, .5)
_CANDIDATES = np.stack(np.meshgrid(_STEPS, _STEPS), axis=-1).reshape(-1, 2)
_SAMPLES = np.arange(-12., 12.25, .5)
_GRID = np.arange(10, 39)  # -7 .. 7, also covering the subpixel kernel


def _background(a, b, size):
    """Power unexplained by a local multiplicative illumination change."""
    def mean(x):
        return cv.boxFilter(x, -1, size, borderType=cv.BORDER_REPLICATE)
    ab, bb = mean(a*b), mean(b*b)
    gain = np.clip(ab/np.maximum(bb, 1.), .25, 2.)
    error = mean(a*a)-gain*(2.*ab-gain*bb)
    return gain, np.maximum(0., error)


def _profile(a, b):
    # Tangential neighbourhoods test if the background texture survives
    # on either side, even if it has a different gain there. Saturate before
    # pooling, so a single letter cannot certify an entire side.
    gain, power = _background(a, b, (3, 5))
    j = _GRID
    outside = (power[:, j-6]+power[:, j-9])*.5
    inside = (power[:, j+6]+power[:, j+9])*.5
    replaced = (inside-outside)/(inside+outside+8.)
    g = .5*(gain[:, j-5]+gain[:, j-7])
    # Subpixel coverage model I = (1-alpha)*g*B + alpha*F across the rim.
    # Eliminate one unknown foreground level F for EVERY ray and offset.
    # Blank-only is the competing hypothesis. No intensity contrast sign
    # is assumed. A line is scored before any location is selected.
    delta = np.arange(-4, 5)
    alpha = .5+.5*np.tanh(delta/2.5)
    s = j[:, None]+delta
    outer = g[..., None]*b[:, s]
    observed = a[:, s]
    partial = observed-(1.-alpha)*outer
    level = np.sum(partial*alpha, axis=2)/np.sum(alpha*alpha)
    step_err = np.mean((partial-level[..., None]*alpha)**2, axis=2)
    empty_err = np.mean((observed-outer)**2, axis=2)
    support = np.maximum(0., empty_err-step_err)/(empty_err+step_err+4.)
    contrast = abs(level-g*b[:, j])
    tolerance = (2.+.10*contrast)**2
    fit = support*tolerance/(tolerance+step_err)
    return fit*(.25+.75*np.maximum(0., replaced))/(1.+outside/16.), replaced


def _integrate(field, design, endpoints):
    # Quadratic B-spline interpolation along each profile. No interpolation
    # between rays and no truncation to locally maximal gradient points.
    x = 14.+2.*(design @ endpoints.T)
    i = np.rint(x).astype(np.int32)
    f = x-i
    rows = np.arange(len(field))[:, None]
    return ((.75-f*f)*field[rows, i] + .5*(.5-f)**2*field[rows, i-1]
            + .5*(.5+f)**2*field[rows, i+1])


def _line(images, a, b):
    segment = b-a
    length = np.linalg.norm(segment)
    _need(length >= 8., "short_rim")
    tangent = segment/length
    inward = tangent[::-1]*[-1., 1.]
    trim = np.clip(.10*length, 1.5, 5.)
    t = np.linspace(trim/length, 1.-trim/length, int(np.clip(length-2.*trim, 6, 192)))
    coords = a+t[:, None, None]*segment+_SAMPLES[None, :, None]*inward
    keep = ((coords >= 0.) & (coords < [639., 479.])).all(axis=(1, 2))
    _need(keep.sum() >= max(6, .8*len(t)), "clipped_strip")
    coords = np.float32(coords[keep])
    score, replacement = _profile(*(cv.remap(im, coords, None, cv.INTER_LINEAR) for im in images))
    t = t[keep]
    design = np.column_stack((1.-t, t))
    values = _integrate(score, design, _CANDIDATES).mean(0)
    peak = _CANDIDATES[values.argmax()]
    # A competitive, disjoint track is ambiguous, even if closer to the
    # original hull. Reject instead of preferring an inner print border.
    delta = _CANDIDATES-peak
    remote = (delta.min(1) >= 2.5) | (delta.max(1) <= -2.5)
    _need(values.max() > .04, "weak_transition")
    _need(not remote.any() or values[remote].max() < .9*values.max(), "ambiguous_transition")
    for step in (.25, .125, .0625, .03125):
        options = peak + step*np.indices((3, 3)).reshape(2, -1).T-step
        options = options[(abs(options) <= _RADIUS).all(1)]
        peak = options[_integrate(score, design, options).sum(0).argmax()]
    _need(abs(peak).max() < _RADIUS, "truncated_transition")
    mass = _integrate(score, design, peak[None])[:, 0]
    change = _integrate(replacement, design, peak[None])[:, 0]
    _need(mass.sum()**2 >= max(4., .22*len(t))*(mass @ mass)
          and min(mass[t < .5].sum(), mass[t >= .5].sum()) > .12*mass.sum(), "isolated_transition")
    _need(mass @ change > .10*mass.sum(), "no_interior_replacement")
    direction = inward-(peak[1]-peak[0])/length*tangent
    line = np.r_[direction, -direction @ a-peak[0]]
    return line/np.linalg.norm(direction)


def corners(image, blank, region):
    """Return six measured xy intersections in panel order, or ValueError."""
    try:
        _need(isinstance(image, np.ndarray) and isinstance(blank, np.ndarray)
              and image.shape == blank.shape == panel.p.SIZE[::-1]
              and image.dtype == blank.dtype == np.uint8, "invalid_eye")
        mask, offset = panel._boundary(image, blank, region)
        seed = panel._hexagon(mask)+offset
        aligned = cv.warpAffine(blank, region[2], panel.p.SIZE, borderMode=cv.BORDER_REPLICATE)
        images = image.astype("f"), aligned.astype("f")
        # A hard shadow can have a convincing step exactly at the hull.
        # Test a separate eroded interior for actual loss of background.
        x, y, w, h = region[1]
        sl = np.s_[y:y+h, x:x+w]
        core = region[0][sl] != 0
        _, power = _background(images[0][sl], images[1][sl], (5, 5))
        _need(core.any() and np.mean(power[core] > 4.) >= .20, "background_survives")
        lines = np.array([_line(images, seed[i-1], seed[i]) for i in range(6)])
        q = np.cross(lines, np.roll(lines, -1, axis=0))
        _need(q[:, 2].min() > .08, "unstable_bend")
        out = q[:, :2]/q[:, 2:]
        _need((out >= 0.).all() and (out < panel.p.SIZE).all()
              and cv.isContourConvex(np.float32(out)), "invalid_intersections")
        _need(abs(out-seed).max() < 2.*_RADIUS, "unsupported_intersections")
        return out
    except Unobserved:
        raise
    except panel.p._Insufficient as exc:
        raise Unobserved(str(exc)) from exc
    except (cv.error, np.linalg.LinAlgError, IndexError, TypeError, ValueError, FloatingPointError) as exc:
        raise Unobserved("invalid_rim") from exc
