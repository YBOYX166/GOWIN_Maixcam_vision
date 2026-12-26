"""Optional exact frame and surface checks for V19.

Only build() invokes the compiler. The first connect() verifies the private
local artifact and exercises both functions. None delegates unsupported
inputs to Python. Measurement rejections must propagate to the caller.
"""
from __future__ import annotations

import ctypes as ct
from functools import lru_cache
from hashlib import sha256
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace
from typing import NamedTuple
from uuid import uuid4
import zlib

import numpy as np

from ..panels import need


SOURCE = Path(__file__).resolve().with_suffix(".cpp")
OUTPUT = SOURCE.parents[4] / ".sim_out" / "v19" / "fast_track"
TOOLCHAIN = Path("D:/computer/mingw64/bin/g++.exe")
FLAGS = ("-O3", "-std=c++17", "-fno-fast-math", "-ffp-contract=off",
         "-Wall", "-Wextra", "-Werror", "-shared", "-static", "-Wl,--no-insert-timestamp")
SOURCE_SHA = sha256(SOURCE.read_bytes()).hexdigest() if SOURCE.is_file() else ""
BUILD_ID = sha256((SOURCE_SHA + " " + " ".join(FLAGS)).encode("ascii")).hexdigest()[:20]
MODULE = OUTPUT / ("fast_track_"+BUILD_ID+".dll")
STAMP = MODULE.with_suffix(".sha256")
WIDTH, HEIGHT, STRIDE = 640, 480, 7
SHAPE = (HEIGHT, WIDTH)
U8, U16, F64 = np.dtype("u1"), np.dtype("<u2"), np.dtype("<f8")
LAYOUT = (("raw_left", U8, 0), ("raw_right", U8, 1),
          ("left", U8, 2), ("right", U8, 3),
          ("disp_q", U16, 4), ("conf", U8, 6))


class Inspection(NamedTuple):
    eyes: tuple
    signal: tuple
    attached: bool


def _native_array(x, dtype, shape):
    return (type(x) is np.ndarray and x.dtype == dtype and x.shape == shape
            and x.flags.c_contiguous and x.flags.aligned)


def _call(fn, *items):
    args = []
    for item in items:
        args.extend((item.ctypes.data, item.nbytes))
    status = fn(*args)
    if status:
        raise ValueError(f"fast_track kernel {fn.__name__} returned {status}")


def _packed(frame):
    if not isinstance(frame, dict):
        return None
    blob = frame.get("raw")
    if type(blob) is not bytes or len(blob) != WIDTH * HEIGHT * STRIDE:
        return None
    raw = np.frombuffer(blob, dtype=U8)
    base = raw.ctypes.data
    for name, dtype, offset in LAYOUT:
        plane = frame.get(name)
        if (type(plane) is not np.ndarray or plane.dtype != dtype
                or plane.shape != SHAPE or plane.strides != (WIDTH * STRIDE, STRIDE)
                or plane.flags.writeable or plane.ctypes.data != base + offset):
            return None
    return raw


class Kernels:
    """One library handle per caller. Python owns all input/output buffers."""

    def __init__(self, library: Path, digest: str):
        library = Path(library)
        if (library != MODULE or library.resolve() != MODULE or library.is_symlink()
                or sha256(library.read_bytes()).hexdigest() != digest):
            raise ValueError("fast_track DLL path or hash")
        self.lib = ct.CDLL(str(library.resolve()))
        for fn, size in ((self.lib.pg_scan, 6), (self.lib.pg_surface, 8), (self.lib.pg_unpack, 5)):
            fn.argtypes = [ct.c_void_p, ct.c_size_t] * size
            fn.restype = ct.c_int

    def unpack(self, frame):
        """Canonical read-only E99 buffers, without four separate strided copies."""
        raw = _packed(frame)
        if raw is None:
            return None
        data = tuple(np.empty(SHAPE,dtype=t) for t in (U8,U8,U16,U8))
        _call(self.lib.pg_unpack,raw,*data)
        for plane in data:
            plane.flags.writeable = False
        return data

    def scan(self, frame, data):
        """Return None on noncanonical inputs so the caller uses baseline."""
        raw = _packed(frame)
        if raw is None or not isinstance(data, (tuple, list)) or len(data) != 4:
            return None
        if not all(_native_array(item, dtype, SHAPE) and not item.flags.writeable
                   for item, dtype in zip(data, (U8, U8, U16, U8))):
            return None
        result = np.empty(9, dtype="<u4")
        _call(self.lib.pg_scan, raw, *data, result)
        crc_l, crc_r, mismatch, sum_l, sum_r, dark_l, dark_r, glare_l, glare_r = map(int, result)
        central = max(sum_l, sum_r) / 12288
        signal = (central < 33, central < 22 and min(dark_l, dark_r) / 12288 > .65,
                  max(glare_l, glare_r) / 12288 >= .125, sum_l / 12288, sum_r / 12288)
        return Inspection((crc_l, crc_r), signal, not mismatch)

    def surface(self, patches, q, conf):
        """Compute the original Patches.measure via an exact, checked native path."""
        if (type(q) is not np.ndarray or type(conf) is not np.ndarray
                or q.ndim != 2 or q.shape != conf.shape or q.dtype != U16 or conf.dtype != U8
                or type(getattr(patches, "seed", None)) is not np.ndarray
                or not isinstance(getattr(patches, "by_face", None), (tuple, list))
                or not isinstance(getattr(patches, "regions", None), (tuple, list))):
            return None
        size = patches.seed.size
        faces = len(patches.by_face)
        if (not 1 <= size <= 2048 or not 2 <= faces <= 3
                or len(patches.regions) != faces
                or any(not isinstance(sections, (tuple, list)) or len(sections) != 8
                       for sections in patches.regions)
                or not _native_array(patches.seed, F64, (size,))
                or not _native_array(getattr(patches, "reference", None), F64, (size,))
                or any(type(a) is not np.ndarray or a.shape != (size,) or a.dtype.kind != "i"
                       for a in (getattr(patches, "y", None), getattr(patches, "x", None)))
                or patches.y.min() < 0 or patches.y.max() >= q.shape[0]
                or patches.x.min() < 0 or patches.x.max() >= q.shape[1]
                or not np.all(np.isfinite(patches.seed))
                or not np.all(np.isfinite(patches.reference))):
            return None
        code = q[patches.y, patches.x]
        flags = conf[patches.y, patches.x]
        if (not _native_array(code, U16, (size,)) or not _native_array(flags, U8, (size,))):
            return None
        groups = np.empty(9 * faces + 3 * size, dtype="<i8")
        k = 0
        for ids, bands in zip(patches.by_face, patches.regions):
            for section in (ids, *bands):
                if type(section) is not np.ndarray or section.ndim != 1 or section.dtype.kind != "i":
                    return None
                length = len(section)
                if length > size or k + length + 1 > len(groups):
                    return None
                groups[k] = length
                groups[k + 1:k + 1 + length] = section
                k += length + 1
        groups = groups[:k]
        if groups.min() < 0 or groups.max() >= size:
            return None
        residual = np.empty(size, dtype=F64)
        weight = np.empty(size, dtype=F64)
        count = np.empty(faces, dtype="<i4")
        _call(self.lib.pg_surface, code, flags, patches.seed, patches.reference,
              groups.astype("<i4"), residual, weight, count)
        need(np.count_nonzero(count) >= 2, "lost_second_surface")
        return residual, weight, count.tolist()


def _selftest(kernels):
    # Deliberately non-identical eyes, gradients, little-endian Q6, and one
    # corrupted high byte at the very last pixel. No sensor traffic required.
    raw = bytes(range(256)) * (WIDTH * HEIGHT * STRIDE // 256)
    frame = dict(raw=raw)
    for name, dtype, offset in LAYOUT:
        frame[name] = np.ndarray(SHAPE, dtype, raw, offset, (WIDTH * STRIDE, STRIDE))
    data = [np.ascontiguousarray(frame[key]) for key, _, _ in LAYOUT[2:]]
    for a in data:
        a.flags.writeable = False
    unpacked = kernels.unpack(frame)
    if unpacked is None or any(b.flags.writeable or not np.array_equal(a, b)
                               for a,b in zip(data,unpacked,strict=True)):
        raise ValueError("fast_track_unpack_selftest")
    expected = tuple(zlib.crc32(raw[i::STRIDE]) for i in (0, 1))
    means = [float(frame[k][48:432:4, 64:576:4].mean()) for k in ("raw_left", "raw_right")]
    if kernels.scan(frame, data) != Inspection(expected, (False, False, False, *means), True):
        raise ValueError("fast_track_scan_selftest")
    data[2].flags.writeable = True
    data[2][-1, -1] ^= 256
    data[2].flags.writeable = False
    mismatch = kernels.scan(frame, data)
    if mismatch is None or mismatch.attached:
        raise ValueError("fast_track_attachment_selftest")
    q = np.full((2, 16), 512, dtype=U16)
    conf = np.full(q.shape, 0xc2, dtype=U8)
    y, x = np.indices(q.shape).reshape(2, -1)
    ids = np.arange(q.size).reshape(q.shape)
    patch = SimpleNamespace(seed=np.full(q.size, 8.125), reference=np.full(q.size, 8.),
                            x=x, y=y, by_face=list(ids),
                            regions=[list(np.split(face, 4))*2 for face in ids])
    test = kernels.surface(patch, q, conf)
    if (test is None or test[2] != [16, 16] or not np.all(test[0] == .125)
            or not np.all(test[1] == .25/(.10*.10+.125*.125))):
        raise ValueError("fast_track_surface_selftest")
    conf[0] = 0xd2
    try:
        kernels.surface(patch, q, conf)
    except ValueError as exc:
        if str(exc) == "lost_second_surface":
            return
        raise
    raise ValueError("fast_track_confidence_selftest")


@lru_cache(maxsize=1)
def connect():
    """Load once per process. Unsupported or unprepared hosts use Python."""
    if os.name != "nt" or ct.sizeof(ct.c_void_p) != 8 or not SOURCE_SHA:
        return None
    try:
        if (MODULE.resolve() != MODULE or STAMP.resolve() != STAMP or
                MODULE.is_symlink() or STAMP.is_symlink()):
            raise ValueError("fast_track_redirected")
        if not MODULE.exists() and not STAMP.exists():
            return None
        if not MODULE.is_file() or not STAMP.is_file():
            raise ValueError("fast_track_incomplete")
        kernels = Kernels(MODULE, STAMP.read_text("ascii").strip())
        _selftest(kernels)
        return kernels
    except (OSError, AttributeError) as exc:
        raise ValueError("fast_track_library") from exc


def scan(frame, data):
    kernels = connect()
    return None if kernels is None else kernels.scan(frame, data)


def surface(patches, q, conf):
    kernels = connect()
    return None if kernels is None else kernels.surface(patches, q, conf)


def build():
    """Prepare one source/flag version. Never replace an existing local DLL."""
    if os.name != "nt" or ct.sizeof(ct.c_void_p) != 8:
        raise RuntimeError("optional build requires Windows x64")
    if (OUTPUT.resolve() != OUTPUT or SOURCE.resolve() != SOURCE
            or not SOURCE_SHA or sha256(SOURCE.read_bytes()).hexdigest() != SOURCE_SHA):
        raise ValueError("fast_track_build_source")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if not MODULE.exists() and not STAMP.exists():
        if MODULE.is_symlink() or STAMP.is_symlink():
            raise ValueError("fast_track_redirected")
        stage = OUTPUT / ("build_"+uuid4().hex+".dll")
        env = dict(os.environ, TMPDIR=str(OUTPUT), TMP=str(OUTPUT), TEMP=str(OUTPUT))
        subprocess.run([str(TOOLCHAIN), *FLAGS, str(SOURCE), "-o", str(stage)],
                       cwd=OUTPUT, env=env, check=True, timeout=120,
                       creationflags=subprocess.CREATE_NO_WINDOW)
        if (stage.resolve() != stage or not stage.is_file() or
                sha256(SOURCE.read_bytes()).hexdigest() != SOURCE_SHA):
            raise ValueError("fast_track_changed")
        tag = sha256(stage.read_bytes()).hexdigest()
        stage.rename(MODULE)
        with STAMP.open("x", encoding="ascii") as out:
            out.write(tag+"\n")
    connect.cache_clear()
    if connect() is None:
        raise RuntimeError("fast_track not built")
    print("Ready", MODULE.name, STAMP.read_text("ascii").strip())


if __name__ == "__main__":
    build()
