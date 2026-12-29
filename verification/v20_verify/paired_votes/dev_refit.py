"""Offline E97 geometry proposal from an existing eight-exposure evidence pair.

The caller binds the stationary burst and must revalidate on its *original*
evidence. Only the temporary numerical proposal sees wide-arm substitutions.
"""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

if __package__:
    from . import opposite
else:
    import opposite


_VGA = (480, 640)
_BATCH = 1024


def _window(initial, cam):
    # bundle.quantized_observations searches individual left-image quads
    # from floor(min)-2 through ceil(max)+2. Include one more pixel for
    # seed reconstruction. The 8/12 px witnesses still see the whole map.
    try:
        keys = ("fx", "fy", "cx", "cy", "d_cx", "baseline_mm")
        params = np.array([cam[k] for k in keys], dtype=float)
        bound = np.array([initial.chart.cam[k] for k in keys], dtype=float)
        corners = np.asarray(initial.proposal["corners"], dtype=float)
    except (KeyError, TypeError, ValueError, OverflowError, AttributeError):
        raise ValueError("wide_invalid_projection") from None
    if (params.shape != (6,) or not np.array_equal(params, bound) or
            not np.isfinite(params).all() or (params[[0, 1, 5]] <= 0.).any()):
        raise ValueError("wide_camera_mismatch")
    if (corners.shape != (8, 3) or not np.isfinite(corners).all()
            or (corners[:, 2] <= 0.).any()):
        raise ValueError("wide_invalid_seed")
    uv = corners[:, :2]/corners[:, 2:]*params[:2]+params[2:4]
    if not np.isfinite(uv).all():
        raise ValueError("wide_invalid_projection")
    x0, y0 = np.clip(np.floor(uv.min(0))-3, 0, _VGA[::-1]).astype(int)
    x1, y1 = np.clip(np.ceil(uv.max(0))+4, 0, _VGA[::-1]).astype(int)
    return x0, y0, x1, y1, float(params[4])


def _substitute(initial, cam, stats):
    med, valid = initial.evidence.observed
    if not (isinstance(med, np.ndarray) and isinstance(valid, np.ndarray)
            and med.shape == valid.shape == _VGA and med.dtype == np.uint16
            and valid.dtype == np.bool_):
        raise ValueError("wide_invalid_observed")
    x0, y0, x1, y1, dc = _window(initial, cam)
    addresses = np.flatnonzero(valid[y0:y1, x0:x1])
    stats.update(original=int(valid.sum()), queried=len(addresses), batches=0,
                 suggested=0, blocked=0, changed=0)
    updated = None
    for start in range(0, len(addresses), _BATCH):
        v, u = np.divmod(addresses[start:start+_BATCH], x1-x0)
        x, y = u+x0, v+y0
        # Read through the original full-frame pair for every batch.
        wide = opposite.restore(med, valid, x, y)[1]
        if wide.shape != x.shape or wide.dtype != np.uint16:
            raise ValueError("wide_invalid_codes")
        suggested = wide != med[y, x]
        # x_right = x_left - raw disparity. d_cx enters only the
        # calibrated positive-depth test, never the right window.
        use = (suggested & (wide > max(0., 64.*dc)) & (wide < 96*64)
               & (wide <= 64*(x-5)))
        n = int(use.sum())
        stats["batches"] += 1
        stats["suggested"] += int(suggested.sum())
        stats["changed"] += n
        stats["blocked"] += int(suggested.sum())-n
        if n:
            if updated is None:
                updated = med.copy()
            updated[y[use], x[use]] = wide[use]
    if updated is None:
        raise ValueError("wide_no_change")
    updated.flags.writeable = False
    return updated, valid


def _numerical(state):
    from geometry_v11.v19 import refine
    return refine.propose(state)


def propose(initial, cam, stats):
    """Return an applied refine dict only. No validation or fallback here."""
    pair = _substitute(initial, cam, stats)
    ev = SimpleNamespace(observed=pair, eyes=initial.evidence.eyes)
    result = _numerical(replace(initial, evidence=ev))
    review = result.get("review", {})
    if review.get("applied") is not True:
        raise ValueError("wide_not_applied:" + str(review.get("reason", "missing_review"))[:72])
    return result
