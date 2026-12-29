"""Cross-fitted one-pixel periodic disparity error on a single planar surface.

q is the RAW disparity in pixels (Q6 / 64), including the principal point
difference. Its phase is never sampled. Each prediction p comes from the
other spatial fold. The forward observation model is q = p + a*sin(2*pi*p).

fit estimates a diagnostic amplitude. To test transfer, supply hold with
an amplitude frozen without this capture or any related view of the object.
salt=0 keeps the predicted phases. A positive integer permutes them in
spatial blocks within each test fold, retaining identical data and planes.
"""
import numpy as np


_PERIOD = 2.*np.pi
_BLOCK = 48
_GUARD = 6  # Adjacent usable integer centres are >=13 px apart across folds.


class _Reject(ValueError):
    pass


def _need(ok, reason):
    if not ok:
        raise _Reject(reason)


def _samples(x, y, q, report):
    x, y, q = (np.asarray(v, dtype=float) for v in (x, y, q))
    _need(x.ndim == 1 and x.shape == y.shape == q.shape, "sample_shape")
    report["n"] = len(x)
    _need(np.isfinite(x).all() and np.isfinite(y).all()
          and ((q > 0.) & (q < 96.)).all(), "invalid_samples")
    _need(len(x) > 0, "insufficient_points")
    # Collapse repeated addresses to an observed upper median. No repeated
    # exposure can increase the geometric rank or the spatial block count.
    order = np.lexsort((q, x, y))
    x, y, q = x[order], y[order], q[order]
    start = np.r_[0, 1+np.flatnonzero((np.diff(x) != 0.) | (np.diff(y) != 0.))]
    mid = start+np.diff(np.r_[start, len(q)])//2
    x, y, q = x[mid], y[mid], q[mid]
    report["unique"] = len(q)
    bx, rx = np.divmod(x, _BLOCK)
    by, ry = np.divmod(y, _BLOCK)
    keep = ((rx >= _GUARD) & (ry >= _GUARD) &
            (rx < _BLOCK-_GUARD) & (ry < _BLOCK-_GUARD))
    report["used"] = n = int(keep.sum())
    _need(n >= 32, "insufficient_points")
    xy = np.column_stack((x[keep], y[keep]))
    cells = np.column_stack((by[keep], bx[keep]))
    blocks, index, counts = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
    index = index.ravel()
    report["blocks"] = len(blocks)
    fold = (blocks.sum(axis=1) % 2)[index]
    # Standardization uses positions only. Keep a common scale so that a
    # very thin or nearly collinear patch remains detectable by the SVD.
    xy = (xy-xy.mean(axis=0))/max(1., np.ptp(xy, axis=0).max())
    return np.c_[np.ones(n), xy], q[keep], fold, index, 1./counts[index]


def _robust(design, values, mass):
    # Huber IRLS with one Q6 quantum as the lower scale. Block masses
    # are independent of residuals. No held sample is removed or downweighted.
    root = np.sqrt(mass)
    last = None
    for _ in range(12):
        coeff, _, rank, sv = np.linalg.lstsq(design*root[:, None], values*root, rcond=None)
        _need(rank == design.shape[1] and sv[-1] > 1.e-5*sv[0], "degenerate_design")
        if last is not None and np.max(abs(coeff-last)) < 1.e-9:
            break
        last = coeff
        err = abs(values-design @ coeff)
        scale = max(1./64., 1.4826*np.median(err))
        root = np.sqrt(mass*np.minimum(1., 1.345*scale/np.maximum(1.e-12, err)))
    return coeff


def _quantiles(values, mass, fractions):
    # Inverse empirical CDF: a populated block always has unit total mass.
    order = np.argsort(values)
    cdf = np.cumsum(mass[order])
    at = np.searchsorted(cdf, np.asarray(fractions)*cdf[-1])
    return values[order[at]]


def _summary(residual, mass):
    median, p95 = _quantiles(abs(residual), mass, [.50, .95])
    return dict(median=float(median), p95=float(p95))


def _permuted(wave, blocks, salt, fold):
    if not salt:
        return wave
    # Preserve runs of neighbours, unlike independent per-pixel draws.
    # With unequal block sizes the concatenated runs are repartitioned.
    cells, inv = np.unique(blocks, return_inverse=True)
    inv = inv.ravel()
    rng = np.random.default_rng([salt, fold])
    order = rng.permutation(len(cells))
    if np.array_equal(order, np.arange(len(order))):
        order = np.roll(order, 1)
    result = np.empty_like(wave)
    result[np.argsort(inv, kind="stable")] = wave[np.argsort(order[inv], kind="stable")]
    return result


def _run(x, y, q, amplitude, salt, *, estimate):
    report = dict(ok=False, reason="", amplitude=None, coverage=0., folds=[])
    try:
        _need(isinstance(salt, (int, np.integer)) and not isinstance(salt, (bool, np.bool_))
              and salt >= 0, "invalid_salt")
        report["salt"] = salt = int(salt)
        if not estimate:
            _need(isinstance(amplitude, (int, float, np.integer, np.floating))
                  and not isinstance(amplitude, (bool, np.bool_))
                  and abs(float(amplitude))*_PERIOD < 1., "nonmonotone_amplitude")
            report["amplitude"] = amplitude = float(amplitude)
        design, q, fold, block, mass = _samples(x, y, q, report)
        _need(all((fold == k).sum() >= 16 for k in (0, 1)), "insufficient_points")
        _need(all(len(np.unique(block[fold == k])) >= 4 for k in (0, 1)),
              "insufficient_blocks")
        raw, adjusted = np.empty_like(q), np.empty_like(q)
        for k in (0, 1):
            test = fold == k
            train = ~test
            theta = _robust(design[train], q[train], mass[train])
            a, b, w = design[test], block[test], mass[test]
            p = a @ theta
            low, high = _quantiles(p, w, [.05, .95])
            wave = np.sin(_PERIOD*p)
            # A long disparity span can still alias onto the same fraction
            # of each integer pixel. Test identifiable sine energy after
            # removing the affine nuisance, before any control permutation.
            affine = np.linalg.lstsq(a*np.sqrt(w[:, None]), wave*np.sqrt(w), rcond=None)[0]
            strength = float(np.sqrt(np.average((wave-a@affine)**2, weights=w)))
            rec = dict(points=len(p), blocks=len(np.unique(b)), coverage=float(high-low),
                       phase_rms=strength)
            report["folds"].append(rec)
            report["coverage"] = min(r["coverage"] for r in report["folds"])
            _need(high-low >= 2., "insufficient_cycles")
            _need(strength >= .25 and len(np.unique(np.floor((p % 1.)*4))) == 4,
                  "insufficient_phase")
            wave = _permuted(wave, b, salt, k)
            err = q[test]-p
            if estimate:
                # Profile out constant and linear prediction drift. These
                # nuisance coefficients are never carried into hold().
                rec["amplitude"] = float(_robust(np.c_[a, wave], err, w)[-1])
            else:
                raw[test] = err
                adjusted[test] = err-amplitude*wave
                rec.update(before=_summary(err, w), after=_summary(adjusted[test], w))
        if estimate:
            first, second = (r["amplitude"] for r in report["folds"])
            report["split_gap"] = abs(first-second)
            _need(max(abs(first), abs(second))*_PERIOD < 1., "nonmonotone_amplitude")
            report["amplitude"] = .5*(first+second)
        else:
            # Count blocks, not pixels, as independent spatial comparisons.
            change = np.bincount(block, weights=mass*(abs(adjusted)-abs(raw)))
            report.update(before=_summary(raw, mass), after=_summary(adjusted, mass),
                          improved_blocks=int((change < 0.).sum()),
                          worsened_blocks=int((change > 0.).sum()))
        report.update(ok=True, reason="ok")
    except _Reject as exc:
        report["reason"] = str(exc)
    except (TypeError, ValueError, OverflowError, FloatingPointError, np.linalg.LinAlgError):
        report["reason"] = "invalid_or_unstable_input"
    return report


def fit(x, y, q, salt=0):
    """Estimate signed px amplitude as the mean of two block-balanced fits.

    coverage is the smaller of the folds' predicted P95-P05 spans in cycles.
    A refused fit has ok=False, a reason and amplitude=None. Inspect split_gap
    before pooling. Do not select captures according to the estimated sign.
    """
    return _run(x, y, q, None, salt, estimate=True)


def hold(x, y, q, amplitude, salt=0):
    """Challenge a frozen signed px amplitude with no refit on held targets.

    before / after are block-balanced median and P95 absolute residuals in
    pixels. Both use the identical other-fold plane. Block win/loss counts
    compare mean absolute residual within each block. Only ok=True is usable.
    """
    return _run(x, y, q, amplitude, salt, estimate=False)
