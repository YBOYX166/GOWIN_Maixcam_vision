"""Small Q6-only ablation of matchcheck, no optical verdicts available."""
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
import numpy as np
from .. import wire
from . import HD, TAU, _anchor, _require, _seal, _support


@dataclass(frozen=True, repr=False)
class Footprint:
    reference: np.ndarray
    stable_region: np.ndarray

    def fingerprint(self):
        h = sha256()
        h.update(self.reference)
        h.update(self.stable_region)
        return h.hexdigest()

    def inspect(self, q, conf):
        _require(isinstance(q, np.ndarray) and isinstance(conf, np.ndarray)
                 and q.shape == conf.shape == self.reference.shape == self.stable_region.shape
                 and q.dtype == np.uint16 and conf.dtype == np.uint8
                 and not np.any(conf & (255 ^ wire.CONF_LIVE)), "live_q6_flags_only")
        return (wire.reliable(q, conf) & self.stable_region
                & (abs(q.astype(np.int32)-self.reference) <= TAU))


def freeze(frames):
    """Use after external freshness and station checks. Reads only Q6 and flags.

    Brightness and temporal uniqueness are not tested in this ablation.
    The eight objects must still be distinct, complete, read-only STILL samples.
    """
    _require(isinstance(frames, (tuple, list)) and len(frames) == 8
             and all(isinstance(f, np.ndarray) and f.dtype == wire.DTYPE and f.shape == HD
                     and f.flags.c_contiguous and not f.flags.writeable for f in frames)
             and not any(np.shares_memory(a, b) for a, b in combinations(frames, 2)),
             "eight_independent_native_still_required")
    reference = _anchor(frames)
    return Footprint(_seal(reference), _seal(_support(reference) == 0))
