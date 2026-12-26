"""Optional packed-frame reductions for one read-only VGA burst.

No temporal state survives a call. The full-frame and two half-window votes
are distinct from field_solve.witness and visibility's lower-median test.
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

from .. import field_solve, panels
from ..optics import native
from ..panels import need
from ..quality import scoped_motion
from .pose_kernel import FLAGS, TOOLCHAIN, supported


SOURCE = Path(__file__).resolve().with_suffix(".cpp")
OUTPUT = SOURCE.parents[4] / ".sim_out" / "v19" / "burst_fast"
SOURCE_SHA = sha256(SOURCE.read_bytes()).hexdigest() if SOURCE.is_file() else ""
BUILD_ID = sha256((SOURCE_SHA + " " + " ".join(FLAGS)).encode("ascii")).hexdigest()[:20]
MODULE = OUTPUT / ("burst_fast_" + BUILD_ID + ".dll")
STAMP = MODULE.with_suffix(".sha256")
SHAPE = (480, 640)
PIXELS = 480*640
CANONICAL = np.dtype([("raw_left", "u1"), ("raw_right", "u1"), ("left", "u1"), ("right", "u1"),
                      ("disp_q", "<u2"), ("conf", "u1")])


def _check_files():
    for path in (SOURCE, OUTPUT, MODULE, STAMP):
        if path.is_symlink() or path.resolve() != path:
            raise ValueError("burst_fast_redirected")
    if not SOURCE_SHA or sha256(SOURCE.read_bytes()).hexdigest() != SOURCE_SHA:
        raise ValueError("burst_fast_source_changed")


def _packed(frames):
    return (len(frames) == 8 and DTYPE == CANONICAL and all(
        type(f) is np.ndarray and f.shape == SHAPE and f.dtype == CANONICAL
        and f.flags.c_contiguous and not f.flags.writeable for f in frames))


def _source(frames):
    need(_packed(frames), "burst_fast_layout")
    return (ct.c_void_p*8)(*(f.ctypes.data for f in frames)), 8, 7*PIXELS


def _args(*arrays):
    return tuple(v for a in arrays for v in (a.ctypes.data, a.size))


class Kernel:
    def __init__(self, library, digest):
        _check_files()
        if (not supported() or library != MODULE or not MODULE.is_file()
                or digest != sha256(MODULE.read_bytes()).hexdigest()):
            raise ValueError("burst_fast_path_or_hash")
        self.digest = digest
        self.lib = ct.CDLL(str(MODULE))
        base = [ct.POINTER(ct.c_void_p), ct.c_size_t, ct.c_size_t]
        for fn, n in ((self.lib.burst_votes, 2), (self.lib.burst_face, 4)):
            fn.argtypes = base + [ct.c_void_p, ct.c_size_t]*n
            fn.restype = ct.c_int

    def votes(self, frames):
        med = np.empty((3, *SHAPE), "u2")
        containers = np.empty((9, *SHAPE), "u1")
        need(self.lib.burst_votes(*_source(frames), *_args(med, containers)) == 0,
             "invalid_burst")
        ev = native.Evidence.__new__(native.Evidence)
        ev.med = med
        ev.pool = containers[3:6]
        ev.pairs = containers[:3].view(bool)
        ev.observed = med[0], containers[6].view(bool)
        ev.eyes = tuple(containers[7:])
        ev.items = frames[-1], frames[3], frames[7]
        return ev

    def face(self, frames, ids, predicted):
        need(0 < len(ids) <= PIXELS and predicted.shape == ids.shape == (len(ids),)
             and ids.dtype == np.intp and predicted.dtype == np.float64,
             "burst_fast_face_layout")
        ids = np.require(ids, requirements=("C", "A"))
        predicted = np.require(predicted, requirements=("C", "A"))
        work = np.empty(len(ids)*4, np.float64)
        output = np.empty((2, 4), np.float64)
        need(self.lib.burst_face(*_source(frames), *_args(ids, predicted, work, output)) == 0
             and np.isfinite(output).all(), "burst_fast_face")
        return output


def evidence(frames, zones=None, *, trace=None):
    """Drop-in native.Evidence or Zones.evidence. Never weaken the raw masks."""
    nominal = zones is None or (type(zones) is scoped_motion.Zones and "evidence" not in vars(zones))
    kernel = connect() if nominal and _packed(frames) else None
    if trace is not None:
        trace["evidence_backend"] = "avx2" if kernel is not None else "reference"
    if kernel is None:
        return native.Evidence(frames) if zones is None else zones.evidence(frames)
    # Other native geometry functions depend on the historical rays library.
    need(native.connect(), "native_unavailable")
    ev = kernel.votes(frames)
    if zones is not None:
        mask = zones.excluded
        ev.pairs[:, mask] = False
        ev.pool[:, mask] = 0
        ev.observed[1][mask] = False
    return ev


def witness(corners, frames, cam, faces=("left", "right"), *, trace=None):
    """Original projection, 9x9 erosion, per-half native and conflict vetoes."""
    kernel = connect() if _packed(frames) else None
    if trace is not None:
        trace["witness_backend"] = "avx2" if kernel is not None else "reference"
    if kernel is None:
        return field_solve.witness(corners, frames, cam, faces)
    s = np.asarray(corners, float)
    need(s.shape == (8, 3) and np.isfinite(s).all(), "invalid_vertices")
    axes = {"left": ([0, 1, 3, 2], 4), "right": ([0, 1, 5, 4], 2),
            "top": ([1, 3, 7, 5], 1)}
    out = {}
    for name in faces:
        ids, opposite = axes[name]
        pts, normal = s[ids], panels.unit(s[opposite]-s[0])
        poly = panels.project(pts, cam)
        patch = np.zeros(SHAPE, "u1")
        cv2.fillConvexPoly(patch, np.rint(poly).astype("i"), 1)
        interior = cv2.erode(patch, np.ones((9, 9), "u1"), borderValue=0)
        flat = np.flatnonzero(interior)
        need(len(flat) >= 64, name+"_face_unresolved")
        y, x = np.divmod(flat, SHAPE[1])
        rays = panels.rays(np.column_stack((x, y)), cam)
        distance = float(pts[0]@normal)
        need(abs(distance) > 1., "grazing_plane")
        inverse_z = rays@normal/distance
        need(np.all(inverse_z > 0.), "behind_camera")
        expected = cam["fx"]*cam["baseline_mm"]*inverse_z+cam["d_cx"]
        parts = []
        for eligible, matches, cells, med in kernel.face(frames, flat, expected):
            need(matches >= 24 and cells >= 4, name+"_native_sparse")
            frac = float(matches/eligible)
            need(frac > .5 and med < .5, name+"_native_conflict")
            parts.append(dict(native=int(eligible), matches=int(matches), cells=int(cells),
                              fraction=frac, median_px=float(med)))
        out[name] = parts
    return out


def _selftest(kernel):
    """Check lane order, valid upper limit, invalid sentinel and half votes."""
    frame = np.zeros(SHAPE, DTYPE)
    strip = frame.ravel()[-16:]
    strip["disp_q"] = np.arange(6129, 6145)
    strip["conf"] = 0xc2
    strip["left"] = np.arange(16)
    strip["right"] = 255-strip["left"]
    frame.flags.writeable = False
    frames = (frame,)*8
    ev = kernel.votes(frames)
    need((ev.med[:, -1, -16:-1] == strip["disp_q"][:-1]).all()
         and (ev.med[:, -1, -1] == 65535).all()
         and (ev.pool[:, -1, -16:-1] == np.array([8, 4, 4])[:, None]).all()
         and (ev.eyes[0][-1, -16:] == strip["left"]).all()
         and (ev.eyes[1][-1, -16:] == strip["right"]).all(), "burst_fast_selftest")
    summary = kernel.face(frames, np.arange(PIXELS-16, PIXELS, dtype=np.intp),
                          strip["disp_q"]/64.)
    need((summary[:, :2] == 15).all() and (summary[:, 3] == 0.).all(),
         "burst_fast_face_selftest")


@lru_cache(maxsize=1)
def connect():
    if not supported() or not SOURCE_SHA:
        return None
    try:
        _check_files()
        if not MODULE.exists() and not STAMP.exists():
            return None
        if not MODULE.is_file() or not STAMP.is_file():
            raise ValueError("burst_fast_incomplete")
        kernel = Kernel(MODULE, STAMP.read_text("ascii").strip())
        _selftest(kernel)
        return kernel
    except (OSError, AttributeError) as exc:
        raise ValueError("burst_fast_library") from exc


def build():
    """Explicit local build only. No fallback DLL names or overwrites."""
    if not supported():
        raise RuntimeError("burst_fast requires Windows x64 AVX2")
    _check_files()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if not MODULE.exists() and not STAMP.exists():
        stage = OUTPUT / ("build_" + uuid4().hex + ".dll")
        env = dict(os.environ, TMPDIR=str(OUTPUT), TMP=str(OUTPUT), TEMP=str(OUTPUT))
        subprocess.run([str(TOOLCHAIN), *FLAGS, str(SOURCE), "-o", str(stage)], cwd=OUTPUT,
                       env=env, check=True, timeout=120, creationflags=subprocess.CREATE_NO_WINDOW)
        _check_files()
        if not stage.is_file() or stage.resolve() != stage:
            raise ValueError("burst_fast_build_changed")
        digest = sha256(stage.read_bytes()).hexdigest()
        stage.rename(MODULE)
        with STAMP.open("x", encoding="ascii") as f:
            f.write(digest+"\n")
    connect.cache_clear()
    kernel = connect()
    if kernel is None:
        raise RuntimeError("burst_fast not built")
    return kernel
