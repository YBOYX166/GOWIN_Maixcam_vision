"""Read already-frozen Q6-only evidence at a predeclared list of sensor sites.

The caller chooses unique addresses before LIVE and validates the whole packet
outside this helper. No mask is inferred from geometry, confidence or LIVE data.
"""
from dataclasses import dataclass
import numpy as np

from .. import wire
from . import HD, TAU, _require, _seal
from .footprint import Footprint


@dataclass(frozen=True, repr=False)
class Sites:
    y: np.ndarray
    x: np.ndarray
    reference: np.ndarray
    admitted: np.ndarray

    def inspect(self, q, conf):
        """One boolean per site, in caller order. No statement about other sites."""
        _require(isinstance(q, np.ndarray) and isinstance(conf, np.ndarray)
                 and q.shape == conf.shape == HD and q.dtype == np.uint16
                 and conf.dtype == np.uint8, "live_q6_flags_only")
        measured = q[self.y, self.x]
        flags = conf[self.y, self.x]
        _require(not np.any(flags & (255 ^ wire.CONF_LIVE)), "unexpected_live_flags")
        return (wire.reliable(measured, flags) & self.admitted
                & (abs(measured.astype(np.int32) - self.reference) <= TAU))


def bind(snapshot, y, x):
    """Sample independent evidence, never add untested sites as 'valid'."""
    _require(isinstance(snapshot, Footprint)
             and snapshot.reference.shape == snapshot.stable_region.shape == HD
             and not snapshot.reference.flags.writeable and not snapshot.stable_region.flags.writeable,
             "need_frozen_footprint")
    y, x = np.asarray(y), np.asarray(x)
    _require(y.shape == x.shape and y.ndim == 1 and y.size > 0
             and all(arr.dtype.kind in "iu" and arr.min() >= 0 and arr.max() < lim
                     for arr, lim in zip([y, x], HD)), "invalid_sites")
    y, x = _seal(y.astype(np.intp)), _seal(x.astype(np.intp))
    _require(len(np.unique(y*HD[1]+x)) == len(y), "duplicate_site")
    return Sites(y, x, _seal(snapshot.reference[y, x]), _seal(snapshot.stable_region[y, x]))
