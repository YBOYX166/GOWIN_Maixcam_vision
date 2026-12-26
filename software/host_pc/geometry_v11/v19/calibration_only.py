"""Session-local rectification addresses and aperture proof, never observations.

Only prepare() may install a table. The two guards materialise independent
array headers on immutable bytes. Neither anchors nor motion masks are cached.
"""
from dataclasses import dataclass
from types import SimpleNamespace
from weakref import ref

import numpy as np

from ..quality import scoped_motion


_RAYS = scoped_motion.Rays
_PROJECT = _RAYS.project
_SHAPE = (480, 640)
_GRID = (*_SHAPE, 2)


def _standard(rays):
    return (type(rays) is _RAYS and scoped_motion.Rays is _RAYS
            and _RAYS.project is _PROJECT and "project" not in vars(rays))


def _layout(a):
    return (a.dtype, a.shape, a.strides, a.ctypes.data, a.flags.writeable)


def _grid(a, dtype):
    return (type(a) is np.ndarray and a.dtype == dtype and a.shape == _GRID
            and a.flags.aligned and a.flags.c_contiguous)


def _immutable(a):
    while type(a) is np.ndarray:
        if a.flags.writeable:
            return False
        a = a.base
    return type(a) is bytes


def _freeze(a):
    return np.ndarray(a.shape, dtype=a.dtype, buffer=a.tobytes())


@dataclass(frozen=True, eq=False, slots=True)
class _Tables:
    owner: ref
    signature: str
    words: np.ndarray
    index: np.ndarray
    usable: np.ndarray
    layouts: tuple
    halo: ref
    footprint: tuple
    addresses: tuple
    apertures: tuple
    max_samples: float

    def maps(self):
        return [None if item is None else np.ndarray(_GRID, dtype="i2", buffer=item)
                for item in self.addresses]

    def masks(self):
        return [np.ndarray(_SHAPE, dtype="u1", buffer=item) for item in self.apertures]


def lookup(rays):
    """Reject a stale, replaced, reinterpreted or borrowed calibration."""
    if not _standard(rays):
        return None
    entry = vars(rays).get("_calibration_only")
    if type(entry) is not _Tables or entry.owner() is not rays:
        return None
    from .tracked_motion import SHAPE, HALO

    if (vars(rays).get("signature") is not entry.signature
            or vars(rays).get("words") is not entry.words
            or vars(rays).get("index") is not entry.index
            or vars(rays).get("usable") is not entry.usable
            or type(SHAPE) is not tuple or SHAPE != _SHAPE
            or entry.halo() is not HALO or type(HALO) is not np.ndarray
            or _layout(HALO) != entry.footprint[0] or HALO.tobytes() != entry.footprint[1]):
        return None
    for a, meta in zip((entry.words, entry.index, entry.usable), entry.layouts, strict=True):
        if _layout(a) != meta or not _immutable(a):
            return None
    return entry


def prepare(rays):
    """Install once on an untouched canonical grid, leaving other paths alone."""
    if not _standard(rays):
        return False
    if "_calibration_only" in vars(rays):
        return lookup(rays) is not None
    from .tracked_motion import Address, SHAPE, HALO
    from .flank import TapCoverage

    fields = vars(rays)
    signature, words = fields.get("signature"), fields.get("words")
    index, usable = fields.get("index"), fields.get("usable")
    if (type(signature) is not str or len(signature) != 64
            or any(c not in "0123456789abcdef" for c in signature)
            or not _grid(words, np.uint32) or not _immutable(words)
            or not _grid(index, np.int32) or not _grid(usable, np.bool_)
            or type(SHAPE) is not tuple or SHAPE != _SHAPE
            or type(HALO) is not np.ndarray or HALO.shape != (9, 9)
            or HALO.dtype != np.uint8 or not HALO.flags.c_contiguous or not np.all(HALO == 1)):
        return False

    # Seal detached buffers first. Earlier references to the caller's writable
    # arrays must never be able to change the geometry of a future challenge.
    frozen = SimpleNamespace(index=_freeze(index), usable=_freeze(usable))
    expected = words != 0xffffffff
    if (not np.array_equal(frozen.usable, expected)
            or not np.array_equal(frozen.index, np.where(expected, words >> 8, 0))
            or frozen.index.max() >= (SHAPE[0] - 1) * SHAPE[1] - 1
            or any(np.count_nonzero(expected[..., i]) < SHAPE[0]*SHAPE[1] // 2 for i in (0, 1))):
        # An incomplete map must fail at the original TapCoverage gate only.
        return False
    halo = _layout(HALO), HALO.tobytes()
    address = Address(frozen)
    coverage = TapCoverage(frozen)
    entries = words, frozen.index, frozen.usable
    cache = _Tables(
        ref(rays), signature, *entries, tuple(map(_layout, entries)), ref(HALO), halo,
        tuple(None if item is None else item.tobytes() for item in address.maps),
        tuple(item.tobytes() for item in coverage.mask), coverage.max_samples,
    )
    rays.index, rays.usable = frozen.index, frozen.usable
    rays._calibration_only = cache
    return True
