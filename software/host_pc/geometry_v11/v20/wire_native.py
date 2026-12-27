"""Accelerated OSH4 decoder with the exact same publication rules as wire.Decoder."""
import ctypes as ct
from functools import lru_cache
from hashlib import sha256
import os
from pathlib import Path
import struct
import subprocess
import tempfile

import numpy as np
from . import wire as w

SRC = Path(__file__).resolve().with_suffix(".cpp")
TARGET = SRC.parents[4] / ".sim_out/v20/native"
ABI = struct.Struct("<dII")
STRIDE = 1456
BATCH = 256
Buffer = ct.c_ubyte * (BATCH*STRIDE)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def names():
    dll = TARGET / ("osh4_" + digest(SRC)[:20] + ".dll")
    return dll, dll.with_suffix(".sha256")


def build():
    if os.name != "nt" or ct.sizeof(ct.c_void_p) != 8 or TARGET.resolve() != TARGET:
        raise RuntimeError("Win64 with a local cache required")
    TARGET.mkdir(parents=True, exist_ok=True)
    lib, tag = names()
    if not lib.exists() and not tag.exists():
        compiler = Path(os.getenv("PG200_MINGW", "D:/computer/mingw64/bin")) / "g++.exe"
        with tempfile.TemporaryDirectory(dir=TARGET) as tmp:
            binary = Path(tmp) / lib.name
            subprocess.run([compiler, "-std=c++17", "-O3", "-static", "-shared", "-Werror",
                            "-Wall", "-Wextra", "-Wl,--no-insert-timestamp", SRC, "-o", binary],
                           timeout=120, check=True, creationflags=subprocess.CREATE_NO_WINDOW)
            if names()[0] != lib:
                raise RuntimeError("source changed")
            binary.rename(lib)
            with tag.open("x", encoding="ascii") as fp:
                fp.write(digest(lib) + "\n")
    connect()
    return digest(lib)


@lru_cache(maxsize=1)
def connect():
    lib, tag = names()
    if (lib.resolve() != lib or tag.resolve() != tag or not lib.is_file() or not tag.is_file()
            or digest(lib) != tag.read_text("ascii").strip()):
        raise ValueError("build the OSH4 receiver before use")
    dll = ct.CDLL(str(lib))
    p, u, r = ct.c_void_p, ct.c_uint32, ct.c_double
    dll.osh4_span.argtypes = [p, u, ct.c_char_p, u, r, r, p, u, p, u]
    dll.osh4_span.restype = u
    dll.osh4_restore.argtypes = [p, u, p, p, p, p, u, u, u]
    dll.osh4_restore.restype = ct.c_int
    dll.osh4_reduce.argtypes = [p, u, p, u]
    dll.osh4_reduce.restype = ct.c_int
    dll.osh4_raster.argtypes = [p, p, p, p, u]
    dll.osh4_raster.restype = ct.c_int
    return dll


def address(buf):
    return ct.addressof(ct.c_ubyte.from_buffer(buf))


def compact_crc(frame):
    if not isinstance(frame, w.Frame) or not frame.full:
        raise ValueError("require_still")
    pts = frame.pixels
    if pts.dtype != w.DTYPE or not pts.flags.c_contiguous or pts.shape != (w.HEIGHT, w.WIDTH):
        raise ValueError("require_native_layout")
    compact = bytearray(w.LIVE * w.PAYLOAD)
    if connect().osh4_reduce(pts.ctypes.data, pts.nbytes, address(compact), len(compact)):
        raise ValueError("invalid_full_observation")
    return w.crc32(compact)


class Raster:
    """Double-buffered 1280x720 display texture. Copy it if held for two swaps."""
    def __init__(self):
        import cv2
        self.lib = connect()
        levels = np.arange(65536, dtype=np.uint16)[:, None]
        gray = cv2.convertScaleAbs(levels, alpha=255./6144.)
        self.palette = np.zeros((65536, 4), "u1")
        self.palette[1:6144, :3] = cv2.applyColorMap(gray[1:6144], cv2.COLORMAP_TURBO)[:, 0]
        self.buffers = np.empty((2, w.HEIGHT, w.WIDTH, 4), "u1")
        self.index = 0

    def draw(self, frame):
        if (not isinstance(frame, w.Frame) or frame.full or frame.q.dtype != np.uint16
                or frame.trusted.dtype != np.bool_ or any(
                    a.shape != (w.HEIGHT, w.WIDTH) or not a.flags.c_contiguous
                    for a in (frame.q, frame.trusted))):
            raise ValueError("live_texture")
        image = self.buffers[self.index]
        if self.lib.osh4_raster(frame.q.ctypes.data, frame.trusted.ctypes.data,
                                self.palette.ctypes.data, image.ctypes.data, w.COUNT):
            raise RuntimeError("OSH4 texture ABI")
        self.index ^= 1
        return image


class Decoder(w.Decoder):
    def __init__(self, binding, **kwargs):
        super().__init__(binding, **kwargs)
        self.lib = connect()

    def _restore(self, full, invalid, excluded):
        shape = w.HEIGHT, w.WIDTH
        keep = np.empty(shape, bool)
        if full:
            pixels = np.frombuffer(bytes(self.data), w.DTYPE).reshape(shape)
            q, c, preview = pixels["disp_q"], pixels["conf"], pixels["left"]
            outputs = None, None, keep.ctypes.data, None
        else:
            pixels = None
            q = np.empty(shape, "<u2")
            c = np.empty(shape, "u1")
            preview = np.empty(shape, "u1")
            outputs = q.ctypes.data, c.ctypes.data, keep.ctypes.data, preview.ctypes.data
        result = self.lib.osh4_restore(address(self.data), len(self.data), *outputs, w.COUNT,
                                        invalid, excluded)
        if result:
            if result in (1, 2):
                raise ValueError("illegal_code" if result == 1 else "point_count")
            raise RuntimeError("OSH4 restore ABI")
        for a in (q, c, keep, preview):
            a.flags.writeable = False
        return q, c, keep, preview, pixels

    def batch(self, buffer, n, start_index=0):
        """Consume one read from a trusted Win64 IOCP queue bound to binding.peer.

        The queue checks the IPv4 address and source port of every datagram.
        The caller owns the buffer until this method has returned.
        """
        if (type(buffer) is not Buffer or type(n) is not int or type(start_index) is not int
                or not 0 <= start_index <= n <= BATCH):
            raise ValueError("io_buffer")
        ptr = ct.addressof(buffer)
        view = memoryview(buffer).cast("B")
        k, result = start_index, []
        while k < n:
            if self.active is not None and self.next_index:
                start = self.next_index
                cap = min(n-k, len(self.seen)-1-start, self.left-1)
                if cap > 0:
                    used = self.lib.osh4_span(
                        ptr + k*STRIDE, cap, self.expected, start, self.last_time,
                        self.start + self.timeout, address(self.data), len(self.data),
                        address(self.seen), len(self.seen))
                    if used:
                        k += used
                        self.last_time = ABI.unpack_from(view, (k-1)*STRIDE)[0]
                        self.left -= used
                        self.next_index += used
                        self.counts["fast_packets"] += used
                        continue
            offset = k*STRIDE
            t, size, match = ABI.unpack_from(view, offset)
            offset += ABI.size
            packet = view[offset:offset+size] if size <= 1440 else b""
            frame = self.push(packet, self.binding.peer if match == 1 else None, t)
            if frame is not None:
                result.append(frame)
            k += 1
        return result
