"""Opt-in Differential.step for a single verified v19 lock.

No compilation on import or connect. Only the explicit build() creates a
source/flags-addressed DLL. The original Differential owns the final gates.
"""
from __future__ import annotations

import ctypes as ct
from functools import lru_cache
from hashlib import sha256
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace
from uuid import uuid4

import numpy as np

from .tracked_fit import Differential, POSE


SOURCE = Path(__file__).resolve().with_suffix(".cpp")
OUTPUT = SOURCE.parents[4] / ".sim_out" / "v19" / "pose_kernel"
TOOLCHAIN = Path("D:/computer/mingw64/bin/g++.exe")
FLAGS = ("-std=c++17", "-O3", "-shared", "-fno-fast-math", "-fno-math-errno",
         "-ffp-contract=off", "-static", "-static-libgcc", "-static-libstdc++",
         "-mavx2", "-Wall", "-Wextra", "-Werror", "-Wl,--no-insert-timestamp")
SOURCE_SHA = sha256(SOURCE.read_bytes()).hexdigest() if SOURCE.is_file() else ""
BUILD_ID = sha256((SOURCE_SHA + " " + " ".join(FLAGS)).encode("ascii")).hexdigest()[:20]
MODULE = OUTPUT / ("pose_kernel_" + BUILD_ID + ".dll")
STAMP = MODULE.with_suffix(".sha256")


def supported():
    """Use the NumPy runtime's CPU/OS dispatch verdict. Unknown means off."""
    if os.name != "nt" or ct.sizeof(ct.c_void_p) != 8:
        return False
    core = getattr(np, "_core", None) or getattr(np, "core", None)
    info = getattr(getattr(core, "_multiarray_umath", None), "__cpu_features__", {})
    return isinstance(info, dict) and info.get("AVX2") is True


def _check_files():
    for path in (SOURCE, OUTPUT, MODULE, STAMP):
        if path.is_symlink() or path.resolve() != path:
            raise ValueError("pose_kernel_redirected")
    if not SOURCE_SHA or sha256(SOURCE.read_bytes()).hexdigest() != SOURCE_SHA:
        raise ValueError("pose_kernel_source_changed")


class Kernel:
    """Hold a single local DLL. Never load a fallback DLL from PATH."""
    def __init__(self, library, digest):
        _check_files()
        if (not supported() or library != MODULE or not MODULE.is_file()
                or digest != sha256(MODULE.read_bytes()).hexdigest()):
            raise ValueError("pose_kernel_path_or_hash")
        self.digest = digest
        self.lib = ct.CDLL(str(MODULE))
        self.solve = self.lib.pose_trial
        self.solve.argtypes = [ct.c_int] + [ct.c_void_p]*7
        self.solve.restype = ct.c_int
        self.faces = self.lib.open_face_trial
        self.faces.argtypes = self.solve.argtypes
        self.faces.restype = ct.c_int


def _array(a, shape):
    if (type(a) is not np.ndarray or a.dtype != np.float64 or a.shape != shape
            or not a.flags.aligned or not a.flags.c_contiguous):
        raise ValueError("pose_kernel_layout")
    return a


class _Calibration(Differential):
    """Keep the exact Differential.update and every caller's current-frame tests."""
    api = "solve"
    counter = "pose"

    def __init__(self, original, kernel, counts):
        self._apply = getattr(kernel, self.api)
        self._counts = counts
        self.engine = original.engine
        self.calibration = original.calibration
        self.orientation = original.orientation
        self._source = self.engine.jac
        n = self._n = len(self._source)
        if not 9 <= n <= 8192:
            raise ValueError("pose_kernel_rows")
        self._rows = _array(self._source, (n, 9)).copy()
        self._columns = self._rows.T.copy(order="C")
        if not np.array_equal(self.orientation, self.engine.reg[np.ix_(POSE, POSE)]):
            raise ValueError("pose_kernel_prior")
        self._constant = tuple(a.copy() for a in self._parameters())
        for a in (*self._constant, self._rows, self._columns):
            if not np.isfinite(a).all():
                raise ValueError("pose_kernel_nonfinite")
            a.flags.writeable = False
        self._addresses = tuple(a.ctypes.data for a in self._constant[:3])

    def _parameters(self):
        return (_array(self.calibration, (self._n,)), _array(self.engine.soft, (self._n,)),
                _array(self.engine.reg, (9, 9)), _array(self.orientation, (5, 5)))

    def _count(self, key):
        if self._counts is not None:
            self._counts[key] = self._counts.get(key, 0) + 1

    def step(self, jac, errors, weights):
        try:
            _array(jac, (self._n, 9))
            _array(errors, (self._n,))
            _array(weights, (self._n,))
            for live, frozen in zip(self._parameters(), self._constant, strict=True):
                if not np.array_equal(live, frozen):
                    raise ValueError("pose_kernel_anchor_changed")
            # Reprojected motion has its own Jacobian. Also detect an in-place
            # update of the original matrix before reusing its packed columns.
            fixed = jac is self._source and np.array_equal(jac, self._rows)
            columns = self._columns if fixed else jac.T.copy(order="C")
            out = np.empty(9, dtype=np.float64)
            status = self._apply(self._n, columns.ctypes.data, errors.ctypes.data,
                                 weights.ctypes.data, *self._addresses, out.ctypes.data)
            if status or not np.isfinite(out).all():
                raise ValueError(f"pose_kernel_rejected_{status}")
            # Resolve roundoff near the two solver-output cutoffs with the
            # original NumPy step. Neither this method nor C++ accepts a box.
            if abs(abs(out[2])-.31) <= 1.e-8 or abs(max(abs(out[6:]))-3.) <= 1.e-8:
                out = super().step(jac, errors, weights)
                self._count(f"portable_{self.counter}_steps")
            else:
                self._count(f"fast_{self.counter}_steps")
            return out
        except ValueError:
            self._count(f"rejected_{self.counter}_steps")
            raise


def install(lock, kernel, counts=None):
    """Install on a session-owned Lock before Confirm or Follow uses it."""
    original = lock.calibration
    if (kernel is None or type(original) is not Differential or "step" in vars(original)
            or original.engine is not lock.engine):
        return False
    if type(kernel) is not Kernel:
        raise ValueError("pose_kernel_handle")
    lock.calibration = _Calibration(original, kernel, counts)
    return True


class _OpenCalibration(_Calibration):
    """A visible fold never owns the metric activation path."""
    api = "faces"
    counter = "open"


def install_open(probe, kernel, counts=None):
    """Only an actual six-vertex Probe can own the preview entry point."""
    from .flank import Probe

    if type(probe) is not Probe or type(kernel) is not Kernel:
        return False
    lock = probe.lock
    original = lock.calibration
    if (type(original) is not Differential or "step" in vars(original)
            or original.engine is not lock.engine):
        return False
    lock.calibration = _OpenCalibration(original, kernel, counts)
    return True


def _selftest(kernel):
    """Both solves, non-diagonal prior, AVX tail, zero weight and a hard refusal."""
    rng = np.random.default_rng(19)
    n = 37
    j = rng.standard_normal((n, 9))
    r = rng.standard_normal((9, 9))
    reg = r.T@r + np.eye(9)
    original = Differential.__new__(Differential)
    original.engine = SimpleNamespace(jac=j, soft=rng.uniform(.15, .65, n), reg=reg)
    original.calibration = rng.normal(0., .25, n)
    original.orientation = reg[np.ix_(POSE, POSE)]
    candidate = _Calibration(original, kernel, None)
    errors, weights = rng.standard_normal(n), rng.uniform(.1, 2., n)
    weights[::7] = 0.
    for matrix in (j, j[:, ::-1].copy()):
        reference = original.step(matrix, errors, weights)
        result = candidate.step(matrix, errors, weights)
        if not np.allclose(result, reference, rtol=1.e-9, atol=1.e-10):
            raise ValueError("pose_kernel_selftest")
    narrow = j.copy()
    narrow[:, 8] = 0.
    preview = _OpenCalibration(original, kernel, None)
    if not np.allclose(preview.step(narrow, errors, weights), original.step(narrow, errors, weights),
                       rtol=1.e-9, atol=1.e-10):
        raise ValueError("pose_kernel_open_selftest")
    try:
        candidate.step(narrow, errors, weights)
    except ValueError as exc:
        if str(exc) != "pose_kernel_rejected_5":
            raise
    else:
        raise ValueError("pose_kernel_metric_rank")
    try:
        candidate.step(j, errors, np.zeros_like(weights))
    except ValueError as exc:
        if str(exc) == "pose_kernel_rejected_4":
            return
        raise
    raise ValueError("pose_kernel_zero_support")


@lru_cache(maxsize=1)
def connect():
    """No artifact or unsupported CPU uses NumPy. Reject damaged installations."""
    if not supported() or not SOURCE_SHA:
        return None
    try:
        _check_files()
        if not MODULE.exists() and not STAMP.exists():
            return None
        if not MODULE.is_file() or not STAMP.is_file():
            raise ValueError("pose_kernel_incomplete")
        kernel = Kernel(MODULE, STAMP.read_text("ascii").strip())
        _selftest(kernel)
        return kernel
    except (OSError, AttributeError) as exc:
        raise ValueError("pose_kernel_library") from exc


def build():
    """Explicit build only. Atomic Windows rename cannot replace another DLL."""
    if not supported():
        raise RuntimeError("pose kernel requires Windows x64 AVX2")
    _check_files()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if not MODULE.exists() and not STAMP.exists():
        stage = OUTPUT / ("build_" + uuid4().hex + ".dll")
        env = dict(os.environ, TMPDIR=str(OUTPUT), TMP=str(OUTPUT), TEMP=str(OUTPUT))
        subprocess.run([str(TOOLCHAIN), *FLAGS, str(SOURCE), "-o", str(stage)], cwd=OUTPUT,
                       env=env, check=True, timeout=120, creationflags=subprocess.CREATE_NO_WINDOW)
        _check_files()
        if not stage.is_file() or stage.resolve() != stage:
            raise ValueError("pose_kernel_build_changed")
        digest = sha256(stage.read_bytes()).hexdigest()
        stage.rename(MODULE)
        with STAMP.open("x", encoding="ascii") as f:
            f.write(digest+"\n")
    connect.cache_clear()
    kernel = connect()
    if kernel is None:
        raise RuntimeError("pose kernel not built")
    return kernel
