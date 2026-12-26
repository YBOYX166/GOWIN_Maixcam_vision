"""Opt-in exact VGA patch statistics for one LocalChange.

Only build() invokes a compiler. Neither importing nor connecting installs
anything on a lock. All acceptance tests and error ordering stay in Python.
"""
from __future__ import annotations

import ctypes as ct
from functools import lru_cache
from hashlib import sha256
import os
from pathlib import Path
import subprocess
from uuid import uuid4

import numpy as np

from ..panels import need
from .lock import LocalChange
from .pose_kernel import FLAGS, TOOLCHAIN, supported


SOURCE = Path(__file__).resolve().with_suffix(".cpp")
OUTPUT = SOURCE.parents[4] / ".sim_out" / "v19" / "change_kernel"
SOURCE_SHA = sha256(SOURCE.read_bytes()).hexdigest() if SOURCE.is_file() else ""
BUILD_ID = sha256((SOURCE_SHA + " " + " ".join(FLAGS)).encode("ascii")).hexdigest()[:20]
MODULE = OUTPUT / ("change_kernel_" + BUILD_ID + ".dll")
STAMP = MODULE.with_suffix(".sha256")
VGA = (480, 640)


def _check_files():
    for path in (SOURCE, OUTPUT, MODULE, STAMP):
        if path.is_symlink() or path.resolve() != path:
            raise ValueError("change_kernel_redirected")
    if not SOURCE_SHA or sha256(SOURCE.read_bytes()).hexdigest() != SOURCE_SHA:
        raise ValueError("change_kernel_source_changed")


class Kernel:
    def __init__(self, library, digest):
        _check_files()
        if (not supported() or library != MODULE or not MODULE.is_file()
                or digest != sha256(MODULE.read_bytes()).hexdigest()):
            raise ValueError("change_kernel_path_or_hash")
        self.digest = digest
        self.lib = ct.CDLL(str(MODULE))
        self.peak = self.lib.change_peak
        self.peak.argtypes = [ct.c_int]*6 + [ct.c_void_p]*6
        self.peak.restype = ct.c_int


def _layout(a, shape, dtype):
    return (type(a) is np.ndarray and a.shape == shape and a.dtype == dtype
            and a.flags.aligned and a.flags.c_contiguous)


def _frozen(a, shape, dtype):
    if not _layout(a, shape, dtype):
        raise ValueError("change_kernel_layout")
    # Back with immutable bytes, not just a reversible writeable flag.
    return np.frombuffer(a.tobytes(), dtype=dtype).reshape(shape)


class _Change(LocalChange):
    def __init__(self, lock, kernel, counts):
        original = lock.change
        self._peak = kernel.peak
        self._counts = counts
        self._engine = lock.engine
        self.cam = original.cam
        self._calibration = self._parameters()
        self._shape = self._engine.nominal.shape
        self._nominal = self._engine.nominal.tobytes()
        fixed = []
        for uv, x, y, anchor, inside in original.bank:
            h, w = inside.shape
            if not (0 < w <= 640 and 0 < h <= 480 and 0 <= x <= 640-w and 0 <= y <= 480-h):
                raise ValueError("change_kernel_bounds")
            fixed.append((_frozen(uv, uv.shape, np.float64), x, y,
                          _frozen(anchor, (h, w), np.uint8), _frozen(inside, (h, w), np.bool_)))
        self.bank = self._fixed = tuple(fixed)
        self._sizes = tuple(row[3].shape for row in fixed)
        if (self._shape not in ((2, 6, 2), (2, 8, 2))
                or not _layout(self._engine.nominal, self._shape, np.float64)
                or np.stack([entry[0] for entry in fixed]).tobytes() != self._nominal):
            raise ValueError("change_kernel_geometry")
        shape = fixed[0][3].shape
        stable = np.zeros(shape, bool) if original.stable is False else original.stable
        self.stable = self._stable = _frozen(stable, shape, np.bool_)

    def _parameters(self):
        return self.cam["fx"], self.cam["baseline_mm"], self.cam["d_cx"]

    def _count(self, key):
        if self._counts is not None:
            self._counts[key] = self._counts.get(key, 0) + 1

    def check(self, eyes, q, confidence, box):
        if (self._engine.cam is not self.cam or self._parameters() != self._calibration
                or not _layout(self._engine.nominal, self._shape, np.float64)
                or self._engine.nominal.tobytes() != self._nominal
                or self.bank is not self._fixed or self.stable is not self._stable):
            raise ValueError("change_kernel_anchor_changed")
        # Non-VGA and strided views do not use the fixed-stride ABI.
        if (type(eyes) not in (tuple, list) or len(eyes) != 2
                or not _layout(eyes[0], VGA, np.uint8) or not _layout(eyes[1], VGA, np.uint8)
                or not _layout(q, VGA, np.uint16) or not _layout(confidence, VGA, np.uint8)):
            self._count("portable_change")
            return super().check(eyes, q, confidence, box)
        self._count("fast_change")
        peak = 0
        for key, image, (uv, x, y, anchor, inside), size in zip(
                ("left", "right"), eyes, self.bank, self._sizes, strict=True):
            if not (_layout(uv, self._shape[1:], np.float64) and _layout(anchor, size, np.uint8)
                    and _layout(inside, size, np.bool_)):
                raise ValueError("change_kernel_layout")
            dx, dy = np.rint(np.median(np.asarray(box[key])-uv, axis=0)).astype(int)
            h, w = size
            xx, yy = x + int(dx), y + int(dy)
            need(0 <= xx <= 640-w and 0 <= yy <= 480-h, "clipped_change")
            args = image.ctypes.data, anchor.ctypes.data, inside.ctypes.data
            value = self._peak(xx, yy, w, h, 0, 0, *args, None, None, None)
            m, local = divmod(value, 64)
            if not 0 <= m <= 510 or local > 36:
                raise ValueError("change_kernel_luma")
            peak = max(peak, local)
            need(peak < 32, "local_occlusion")
            if key == "left":
                z_min = min(v[2] for v in box["corners"])
                limit = self.cam["fx"]*self.cam["baseline_mm"]/z_min+self.cam["d_cx"]
                # q is an unsigned integer, strictly between 0 and 6144.
                # q > cutoff is equivalent to q > floor(cutoff) on this set.
                cutoff = (limit+1.)*64.
                floor_q6 = int(max(0., cutoff)) if cutoff < 6143 else 6143
                if not _layout(self.stable, (h, w), np.bool_):
                    raise ValueError("change_kernel_layout")
                near = self._peak(xx, yy, w, h, m-255, floor_q6, *args, q.ctypes.data,
                                  confidence.ctypes.data, self.stable.ctypes.data)
                if not 0 <= near <= 36:
                    raise ValueError("change_kernel_depth")
                need(near < 24, "nearer_occlusion")
        return peak


def install(lock, kernel, counts=None):
    """Replace just one plain LocalChange. No global patches or gate changes."""
    original = lock.change
    if (kernel is None or type(original) is not LocalChange or "check" in vars(original)
            or "patch" in vars(original) or original.cam is not lock.engine.cam
            or len(original.bank) != 2):
        return False
    if type(kernel) is not Kernel:
        raise ValueError("change_kernel_handle")
    lock.change = _Change(lock, kernel, counts)
    return True


def _selftest(kernel):
    """Even negative median, truncated edges, and both depth boundary flags."""
    image = np.full(VGA, 99, np.uint8)
    anchor = np.full((4, 8), 100, np.uint8)
    inside = np.ones_like(anchor, dtype=bool)
    image[0, 0] = 98
    image[1, :6] = 128
    args = image.ctypes.data, anchor.ctypes.data, inside.ctypes.data
    score = kernel.peak(0, 0, 8, 4, 0, 0, *args, None, None, None)
    q = np.full(VGA, 6143, np.uint16)
    conf = np.full(VGA, 0xc2, np.uint8)
    conf[0, 2:4] = 0xd2
    q[0, 4:6] = 6142, 6144
    near = kernel.peak(0, 0, 8, 4, -1, 6142, *args, q.ctypes.data,
                       conf.ctypes.data, inside.ctypes.data)
    if score != 254*64+6 or near != 20:
        raise ValueError("change_kernel_selftest")


@lru_cache(maxsize=1)
def connect():
    if not supported() or not SOURCE_SHA:
        return None
    try:
        _check_files()
        if not MODULE.exists() and not STAMP.exists():
            return None
        if not MODULE.is_file() or not STAMP.is_file():
            raise ValueError("change_kernel_incomplete")
        kernel = Kernel(MODULE, STAMP.read_text("ascii").strip())
        _selftest(kernel)
        return kernel
    except (OSError, AttributeError) as exc:
        raise ValueError("change_kernel_library") from exc


def build():
    """Explicit local build with the exact opt-in pose kernel compiler flags."""
    if not supported():
        raise RuntimeError("change kernel requires Windows x64 AVX2")
    _check_files()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if not MODULE.exists() and not STAMP.exists():
        stage = OUTPUT / ("build_" + uuid4().hex + ".dll")
        env = dict(os.environ, TMPDIR=str(OUTPUT), TMP=str(OUTPUT), TEMP=str(OUTPUT))
        subprocess.run([str(TOOLCHAIN), *FLAGS, str(SOURCE), "-o", str(stage)], cwd=OUTPUT,
                       env=env, check=True, timeout=120, creationflags=subprocess.CREATE_NO_WINDOW)
        _check_files()
        if not stage.is_file() or stage.resolve() != stage:
            raise ValueError("change_kernel_build_changed")
        digest = sha256(stage.read_bytes()).hexdigest()
        stage.rename(MODULE)
        with STAMP.open("x", encoding="ascii") as f:
            f.write(digest+"\n")
    connect.cache_clear()
    kernel = connect()
    if kernel is None:
        raise RuntimeError("change kernel not built")
    return kernel
