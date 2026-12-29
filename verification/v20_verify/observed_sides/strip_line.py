"""Measure one grayscale edge with a spatially held-out strip challenge.

The segment sets the sampling band only. Keep the original single-line
result when unambiguous. For an apparent second track, ask whether a
sharp transition recurs at a fixed predicted phase in disjoint strips.
"""
import numpy as np

if __package__:
    from . import trace_sides as trace
else:
    import trace_sides as trace


def _fit(t, pos, sharp):
    # Same primary estimator as trace._line, without its final rival test.
    design = np.column_stack((1.-t, t))
    minimum = max(7, .55*len(t))
    trace._need(sharp.any(axis=1).sum() >= minimum, "weak_strip")
    coeff = trace._vote(t, pos, sharp)
    for _ in range(5):
        chosen, error = trace._nearest(pos, sharp, design @ coeff)
        weight = np.maximum(0., 1.-(error/1.35)**2)
        trace._need((weight > 0.).sum() >= minimum, "incoherent_strip")
        coeff = np.linalg.lstsq(design*weight[:, None], chosen*weight, rcond=None)[0]
    trace._need(abs(coeff).max() <= 5., "outside_search")
    return coeff


def _derivatives(samples, offset):
    # Align rows to a fixed prediction, never to their nearest peak.
    # Integrate signed derivatives in three adjacent two-pixel cells.
    at = offset[:, None] + np.array([-3., -1., 1., 3.])
    idx = (at-trace._TAPS[0])/(trace._TAPS[1]-trace._TAPS[0])
    lo = np.floor(idx).astype(np.intp)
    row = np.arange(len(samples))[:, None]
    values = samples[row, lo] + (idx-lo)*(samples[row, lo+1]-samples[row, lo])
    return np.diff(values, axis=1)


def _localized(d):
    # A ramp has zero central excess. Signed shoulders preserve a thin
    # stripe even when the opposite boundary is nearby.
    center = d[..., 1]
    excess = center-.5*(d[..., 0]+d[..., 2])
    return (abs(center) >= 4.) & (excess*np.sign(center) >= .25*abs(center))


def _held_primary(t, samples, pos, sharp, predicted, blocks):
    rows = np.concatenate(blocks)
    _, err = trace._nearest(pos, sharp, predicted)
    ok = rows[err[rows] < 1.1]
    trace._need(len(ok) >= max(7, .55*len(rows)) and
                (t[ok] < .35).sum() >= 2 and (t[ok] > .65).sum() >= 2,
                "partial_strip")
    trace._need(np.median(err[ok]) <= .45, "scattered_strip")
    d = _derivatives(samples, predicted)
    # Polarity may change between strips. A single strip must contain
    # enough mutually consistent light-to-dark or dark-to-light samples.
    locked = [b for b in blocks if _localized(np.median(d[b], axis=0))
              and (err[b] < 1.1).sum() > len(b)/2]
    trace._need(len(locked) >= .55*len(blocks), "weak_strip_contrast")


def _veto(t, samples, pos, other, predicted, blocks):
    _, err = trace._nearest(pos, other, predicted)
    d = _derivatives(samples, predicted)
    rows = np.concatenate(blocks)
    # Even a dashed/reversing print is evidence against uniqueness when
    # its peaks recur at a subpixel-locked location across the span.
    tight = rows[(err[rows] <= .45) & _localized(d[rows])]
    if len(tight) >= .4*len(rows) and np.ptp(t[tight]) >= .45:
        raise ValueError("ambiguous_edge")
    # Weaker ink can have less accurate peaks. Check its signed intensity
    # profile over short strips before concluding that it is clutter.
    locked = [b for b in blocks if (err[b] < 1.1).sum() >= .4*len(b)
              and _localized(np.median(d[b], axis=0))]
    if len(locked) >= .4*len(blocks) and np.ptp(t[np.concatenate(locked)]) >= .45:
        raise ValueError("ambiguous_edge")


def _resolve(image, start, edge, length, normal):
    t, samples = trace._profiles(image, start, edge, length, normal)
    nblocks = min(16, len(t)//5)
    trace._need(nblocks >= 6, "short_ambiguous_strip")
    blocks = np.array_split(np.arange(len(t)), nblocks)
    pos, sharp, peaks = trace._peaks(samples)
    design = np.column_stack((1.-t, t))
    full = _fit(t, pos, sharp)
    # Check the original strongest rival as well. A competing texture
    # winning one fold must not hide a parallel line.
    other = peaks & (abs(pos-(design @ full)[:, None]) > 1.5)
    _veto(t, samples, pos, other, design @ trace._vote(t, pos, other), blocks)
    folds = []
    for k in (0, 1):
        train, held = np.concatenate(blocks[k::2]), blocks[1-k::2]
        coeff = _fit(t[train], pos[train], sharp[train])
        predicted = design @ coeff
        _held_primary(t, samples, pos, sharp, predicted, held)
        folds.append(coeff)
        other = peaks & (abs(pos-predicted[:, None]) > 1.5)
        if other[train].any():
            rival = trace._vote(t[train], pos[train], other[train])
            _veto(t, samples, pos, other, design @ rival, held)
    trace._need(abs(folds[0]-folds[1]).max() < 1.1 and
                np.max(abs(np.asarray(folds)-full)) < 1.1, "unstable_strip")
    d = edge+(full[1]-full[0])*normal
    n = np.array([-d[1], d[0]])/np.linalg.norm(d)
    return np.r_[n, -n @ (start+full[0]*normal)]


def locate(image, start, edge, length, normal):
    """Return float64 [a,b,c] in image pixels, with [a,b] facing normal.

    edge is the full end-minus-start vector. A clipped, weak, ambiguous
    or otherwise unsupported measurement raises ValueError(reason).
    """
    trace._need(isinstance(image, np.ndarray) and image.ndim == 2 and
                image.dtype == np.uint8, "invalid_image")
    try:
        start, edge, normal = (np.asarray(a, dtype=np.float64) for a in (start, edge, normal))
        length = float(length)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("invalid_segment") from None
    trace._need(all(a.shape == (2,) and np.isfinite(a).all() for a in (start, edge, normal))
                and np.isfinite(length) and np.isclose(np.linalg.norm(edge), length)
                and np.isclose(np.linalg.norm(normal), 1.) and
                abs(normal @ edge) <= 1.e-5*length, "invalid_segment")
    trace._need(length >= 11., "short_edge")
    try:
        try:
            line, _ = trace._line(image, start, edge, length, normal)
        except ValueError as exc:
            if str(exc) != "ambiguous_edge":
                raise
            line = _resolve(image, start, edge, length, normal)
    except (np.linalg.LinAlgError, FloatingPointError):
        raise ValueError("unstable_line") from None
    return line if line[:2] @ normal > 0. else -line
