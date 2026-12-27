"""Bounded preparation and per-solve residual reuse for the 720p diagnostic.

Nothing from the next three LIVE observations is visible here. The
reference readout and joint solver remain available as independent controls.
"""
from collections import OrderedDict
from zlib import crc32

import numpy as np

from ... import burst, measure
from ...panels import need
from .. import constrained as ref
from ..constrained import readout as r
from ..hd_evidence import DTYPE, HD


def _pair(f):
    return (f["raw_left"].copy(), f["raw_right"].copy())


def inspect(first):
    """Check all 14 endpoint differences, CRC each contiguous plane once."""
    need(isinstance(first, (tuple, list, np.ndarray)) and len(first) == 8 and
         all(type(f) is np.ndarray and f.shape == HD and f.dtype == DTYPE
             and f.flags.c_contiguous and not f.flags.writeable for f in first),
         "read_only_hd_burst")
    last = _pair(first[-1])
    hashes, scores = [], []
    for f in first[:-1]:
        eyes = _pair(f)
        hashes.extend(map(crc32, eyes))
        scores.extend(burst.change(a, b) for a, b in zip(eyes, last, strict=True))
        del eyes
    hashes.extend(map(crc32, last))
    for eye in (0, 1):
        need(len(set(hashes[eye::2])) == 8, "repeated_eye")
    need(0. <= float(max(scores)) <= 1., "moved_surface")
    need(len(set(hashes)) == 16, "aliased_exposures")
    return tuple(hashes)


def prepare(first, cam):
    """Use the frozen occupancy, train/check split, contour and plane gates."""
    return _prepare(first, cam, r.extent.Occupancy)


def _prepare(first, cam, reader):
    cam = r.hd.camera(cam, require_hd=True)
    signatures = inspect(first)
    reason = "ok"
    try:
        columns = reader(r.extent.Scene(first, cam))
        try:
            vertices = columns.start().points()
            seed = dict(r.hd.geometry(dict(corners=vertices), cam), method="walls")
        except measure.NUMERIC as exc:
            reason = str(exc)[:96]
            seed = r._partial(columns, cam)
        # In particular, do not keep Scene.eyes during the split-half pass.
        del columns
    except measure.NUMERIC as exc:
        return r.Visit(cam, signatures, None, False, str(exc)[:96], (), None, None, None)
    train, check = r.faceprint.average([first[:4], first[4:]])
    try:
        contour = r.lines.extract(train, np.asarray(seed["corners"]), cam, radius=3.)
    except measure.NUMERIC:
        contour = None
    planes = r.planes(first, cam, seed)
    return r.Visit(cam, signatures, seed, reason == "ok", reason, planes, contour, train, check)


class _Residuals:
    """A tiny exact cache owned by one visit in one synchronous freeze.

    Finite differences of another visit's pose do not change this visit's
    residual. Compare bytes, never rounded coordinates or fitted sizes.
    Camera and observations are fixed for the duration of this solve.
    """
    LIMIT = 4
    ENTRY_BYTES = 256 * 1024

    def __init__(self, visit):
        self.visit = visit
        self.recent = OrderedDict()
        self.hits = self.misses = 0

    def __getattr__(self, name):
        return getattr(self.visit, name)

    def discrepancy(self, corners, fb):
        if (type(corners) is not np.ndarray or corners.dtype != np.float64
                or corners.shape != (8, 3) or type(fb) not in (float, np.float64)):
            return self.visit.discrepancy(corners, fb)
        key = (corners.tobytes(), np.float64(fb).tobytes(), type(fb))
        hit = self.recent.get(key)
        if hit is not None:
            self.hits += 1
            self.recent.move_to_end(key)
            return hit
        self.misses += 1
        value = self.visit.discrepancy(corners, fb)
        if value.nbytes <= self.ENTRY_BYTES:
            value.flags.writeable = False
            if len(self.recent) == self.LIMIT:
                self.recent.popitem(last=False)
            self.recent[key] = value
        return value


def freeze(visits, *, confirmed, same_support, ablate=False, stats=None):
    """Retain the exact reference print links, solver, rejection policy and seal."""
    need(confirmed is True and same_support is True, "witness_required")
    need(len(visits) == 3, "three_static_visits_required")
    slots = [_Residuals(v) for v in visits]
    try:
        return ref.freeze(slots, confirmed=confirmed, same_support=same_support, ablate=ablate)
    finally:
        if stats is not None:
            stats.update(hits=sum(s.hits for s in slots), misses=sum(s.misses for s in slots),
                         retained_at_return=sum(v.nbytes for s in slots for v in s.recent.values()))
        for s in slots:
            s.recent.clear()
