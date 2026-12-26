"""Single-use burst motion summary for acquire.cold.

Reuse pg200_anchor's packed 6x6 sums, not any earlier track's answer. Preserve
the original motion checkpoint before asking for the scoped exclusion zones.
No device access, compilation on import or modification of global functions.
"""
from __future__ import annotations

import ctypes as ct
from functools import lru_cache
from hashlib import sha256
import os
from pathlib import Path
import subprocess
from uuid import uuid4

import cv2
import numpy as np
from udp_contest_v9 import DTYPE

from .. import burst
from ..panels import need
from ..quality import scoped_motion
from . import tracked_kernel as packed
from .pose_kernel import FLAGS, TOOLCHAIN, supported
from .tracked_motion import DISPARITIES, HALO, WINDOW


SOURCE = Path(__file__).resolve().with_suffix(".cpp")
OUTPUT = SOURCE.parents[4] / ".sim_out" / "v19" / "cold_extra"
SOURCE_SHA = sha256(SOURCE.read_bytes()).hexdigest() if SOURCE.is_file() else ""
BUILD_ID = sha256((SOURCE_SHA + " " + " ".join(FLAGS)).encode("ascii")).hexdigest()[:20]
MODULE = OUTPUT / ("cold_extra_" + BUILD_ID + ".dll")
STAMP = MODULE.with_suffix(".sha256")
IMAGE, SMALL = (480, 640), (238, 318)


def _check_files():
    for path in (SOURCE, OUTPUT, MODULE, STAMP, packed.MODULE, packed.STAMP):
        if path.is_symlink() or path.resolve() != path:
            raise ValueError("cold_extra_redirected")
    if not SOURCE_SHA or sha256(SOURCE.read_bytes()).hexdigest() != SOURCE_SHA:
        raise ValueError("cold_extra_source_changed")


def _array(a, shape, dtype):
    return (type(a) is np.ndarray and a.shape == shape and a.dtype == dtype
            and a.flags.aligned and a.flags.c_contiguous)


def _args(*arrays):
    return tuple(value for a in arrays for value in (a.ctypes.data, a.size))


class Kernel:
    def __init__(self, library, digest):
        _check_files()
        if (not supported() or library != MODULE or not MODULE.is_file()
                or digest != sha256(MODULE.read_bytes()).hexdigest()):
            raise ValueError("cold_extra_path_or_hash")
        if packed.MODULE.exists() != packed.STAMP.exists():
            raise ValueError("cold_extra_anchor_incomplete")
        if (not packed.MODULE.is_file() or not packed.STAMP.is_file()
                or packed.STAMP.read_text("ascii").strip() != packed.digest(packed.MODULE)):
            raise ValueError("cold_extra_anchor_digest")
        self.anchor = packed.library()
        if self.anchor is None:
            raise ValueError("cold_extra_anchor_missing")
        scale = packed.normalization()
        need(_array(scale, (2*36*255+1,), np.float32) and np.isfinite(scale).all(),
             "cold_extra_scale")
        self.scale = np.frombuffer(scale.tobytes(), np.float32)
        self.digest = digest
        self.lib = ct.CDLL(str(MODULE))
        for fn in (self.lib.cold_motion, self.lib.cold_project):
            fn.argtypes = [ct.c_void_p, ct.c_size_t]*4
            fn.restype = ct.c_int

    def scan(self, frames):
        scans = np.empty((8, *SMALL), "<u4")
        for frame, target in zip(frames, scans, strict=True):
            need(self.anchor.pg200_anchor(*packed.address(frame), *_args(target)) == 0,
                 "cold_extra_anchor")
        scores = np.empty(2, np.float64)
        hits = np.empty((2, *SMALL), np.uint8)
        need(self.lib.cold_motion(*_args(scans, self.scale, hits, scores)) == 0
             and np.isfinite(scores).all() and 0. <= scores[1] <= scores[0],
             "cold_extra_motion")
        return float(scores[0]), float(scores[1]), hits

    def project(self, hits, rays):
        hot = np.zeros((2, *IMAGE), "u1")
        hot[:, 3:-2:2, 3:-2:2] = hits
        for eye in hot:
            cv2.dilate(eye, HALO, dst=eye)
        projected = np.empty_like(hot)
        index, usable = rays.index, rays.usable
        if not (_array(index, (*IMAGE, 2), np.int32) and _array(usable, (*IMAGE, 2), np.bool_)):
            return tuple(rays.project(plane, k).astype("u1") for k, plane in enumerate(hot))
        need(self.lib.cold_project(*_args(hot, index, usable, projected)) == 0, "grid_address")
        return projected


class Motion:
    """Private to one nomination. No candidate, ray grid or prior result survives."""
    def __init__(self, frames, kernel):
        self._frames = tuple(frames)
        self.backend = "packed" if kernel is not None else "portable"
        self._kernel = kernel
        if kernel is None:
            self.score = burst.check([(f["raw_left"].copy(), f["raw_right"].copy())
                                      for f in frames])
        else:
            self.score, self._retained, self._hits = kernel.scan(self._frames)
            self._hits.flags.writeable = False

    def inspect(self, rays):
        # Preserve the caller's earlier moved_surface guard when rays is None.
        # A subclass or custom mapper must keep its own project implementation.
        if (self._kernel is None or type(rays) is not scoped_motion.Rays
                or "project" in vars(rays)):
            return scoped_motion.inspect(self._frames, rays)
        need(self._retained <= 1., "global_lighting_change")
        need(self.score > 1., "globally_static")
        a, b = self._kernel.project(self._hits, rays)
        need((a | b).mean() < .08, "broad_motion")
        blocked = cv2.dilate(b, DISPARITIES, anchor=(95, 0))
        blocked |= a
        protected = cv2.dilate(blocked, WINDOW).astype(bool)
        need(protected.any() and protected.mean() < .22, "broad_motion")
        return scoped_motion.Zones(self.score, self._retained, protected)


def motion(frames):
    """Return the full-frame score first. Inspect only on the original motion path."""
    need(len(frames) == 8 and all(f.shape == IMAGE and f.dtype == DTYPE
         and not f.flags.writeable for f in frames), "read_only_burst")
    kernel = connect() if all(_array(f, IMAGE, DTYPE) for f in frames) else None
    return Motion(frames, kernel)


def _selftest(kernel):
    # Exercise both independent lanes, first and last windows, and a retained peak.
    scans = np.zeros((8, *SMALL), "<u4")
    scans[0, 0, 0] = 36*9
    scans[6, 1, 1] = 36*10
    scans[2, -1, -1] = (36*18) << 16
    scores = np.empty(2, np.float64)
    hits = np.empty((2, *SMALL), "u1")
    need(kernel.lib.cold_motion(*_args(scans, kernel.scale, hits, scores)) == 0
         and tuple(scores) == (2., 1.) and hits.sum() == 2 and hits[0, 1, 1]
         and hits[1, -1, -1], "cold_extra_selftest")
    hot = np.zeros((2, *IMAGE), "u1")
    hot[0, 1, 1] = hot[1, 0, 1] = 1
    index = np.zeros((*IMAGE, 2), "i4")
    usable = np.zeros_like(index, bool)
    usable[0, 1, 0] = usable[1, 0, 1] = True
    projected = np.empty_like(hot)
    need(kernel.lib.cold_project(*_args(hot, index, usable, projected)) == 0
         and projected.sum() == 2 and projected[0, 0, 1] and projected[1, 1, 0],
         "cold_extra_project_selftest")


@lru_cache(maxsize=1)
def connect():
    """An absent optional kernel uses the original check. Reject a broken installation."""
    if not supported() or not SOURCE_SHA:
        return None
    try:
        _check_files()
        if not MODULE.exists() and not STAMP.exists():
            return None
        if not MODULE.is_file() or not STAMP.is_file():
            raise ValueError("cold_extra_incomplete")
        kernel = Kernel(MODULE, STAMP.read_text("ascii").strip())
        _selftest(kernel)
        return kernel
    except (OSError, AttributeError) as exc:
        raise ValueError("cold_extra_library") from exc


def build():
    """Requires the existing, independently sealed pg200_anchor library."""
    if not supported():
        raise RuntimeError("cold extra requires Windows x64 AVX2")
    _check_files()
    if packed.library() is None:
        raise RuntimeError("build tracked_kernel first")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if not MODULE.exists() and not STAMP.exists():
        stage = OUTPUT / ("build_" + uuid4().hex + ".dll")
        env = dict(os.environ, TMPDIR=str(OUTPUT), TMP=str(OUTPUT), TEMP=str(OUTPUT))
        subprocess.run([str(TOOLCHAIN), *FLAGS, str(SOURCE), "-o", str(stage)], cwd=OUTPUT,
                       env=env, check=True, timeout=120, creationflags=subprocess.CREATE_NO_WINDOW)
        _check_files()
        if not stage.is_file() or stage.resolve() != stage:
            raise ValueError("cold_extra_build_changed")
        digest = sha256(stage.read_bytes()).hexdigest()
        stage.rename(MODULE)
        with STAMP.open("x", encoding="ascii") as f:
            f.write(digest+"\n")
    connect.cache_clear()
    kernel = connect()
    if kernel is None:
        raise RuntimeError("cold extra not built")
    return kernel
