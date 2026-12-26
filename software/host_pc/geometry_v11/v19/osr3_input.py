"""Explicit OSR3/V5 ingress. No auto-detection, no change to the OSR2 default.

The wire step 9 is *per pair*. In memory, restore to the existing 5-byte
raw-left, raw-right, Q6 little-endian, confidence layout. The base decoder
checks Q4 remapping, original CRC, E99 certificate, time and every XYZ slot.
"""
import ctypes as ct
from functools import lru_cache
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time

import udp_contest_v9 as wire
from .. import isolated_input, queued_reader
from ..quality.cloud_profile import SIZE
from . import compact, gather, queue_epoch


HERE = Path(__file__).resolve()
CPP = HERE.with_name("osr3_wire.cpp")
TARGET = gather.TARGET
LIBRARY = TARGET / ("osr3_" + gather.digest(CPP)[:20] + ".dll")
TAG = LIBRARY.with_suffix(".sha256")
BLOCKS, PIXELS, LAST_PIXELS = 1067, 288, 192
SIDE, PREFIX, LENGTH = 96, 128, 1424
LAST_END = PREFIX + (LAST_PIXELS // 2) * 9
if ((BLOCKS-1)*SIDE != SIZE or (BLOCKS-1)*PIXELS+LAST_PIXELS != compact.N
        or PREFIX+PIXELS//2*9 != LENGTH or wire.HEAD.size != 32):
    raise RuntimeError("unsupported OSR3 layout")


def version():
    if not (LIBRARY.resolve() == LIBRARY and TAG.resolve() == TAG and LIBRARY.is_file()
            and TAG.is_file() and TAG.read_text("ascii").strip() == gather.digest(LIBRARY)):
        raise ValueError("build and check the OSR3 library")
    return dict(cpp=gather.digest(CPP), interface=gather.digest(HERE), library=gather.digest(LIBRARY))


@lru_cache(maxsize=1)
def connect():
    version()
    dll = ct.CDLL(str(LIBRARY))
    p, n = ct.c_void_p, ct.c_uint
    dll.pg_osr3_unpack.argtypes = [ct.c_char_p, n, p, n]
    dll.pg_osr3_unpack.restype = ct.c_int
    dll.pg_osr3_span.argtypes = [p, n, ct.c_char_p, n, ct.c_double, ct.c_double] + [p, n]*3
    dll.pg_osr3_span.restype = n
    return dll


def build():
    if not (os.name == "nt" and ct.sizeof(ct.c_void_p) == 8 and TARGET.resolve() == TARGET):
        raise RuntimeError("verified Windows x64 toolchain required")
    TARGET.mkdir(parents=True, exist_ok=True)
    if not LIBRARY.exists() and not TAG.exists():
        compiler = Path(os.getenv("PG200_MINGW", "D:/computer/mingw64/bin")) / "g++.exe"
        with tempfile.TemporaryDirectory(dir=TARGET) as temp:
            dll = Path(temp) / LIBRARY.name
            subprocess.run([compiler, "-std=c++17", "-O3", "-Wall", "-Wextra", "-Werror",
                            "-static", "-shared", "-Wl,--no-insert-timestamp", CPP, "-o", dll],
                           check=True, timeout=180, creationflags=subprocess.CREATE_NO_WINDOW)
            dll.rename(LIBRARY)
            with TAG.open("x", encoding="ascii") as f:
                f.write(gather.digest(LIBRARY)+"\n")
    connect()
    return version()


class Decoder(compact.Decoder):
    def __init__(self, spec, grid, key):
        # Reuse E99 buffers and the immutable verification path. No OSR2
        # header or packet is consumed by this session.
        super().__init__(spec, grid, key, "OSR2")
        self.mode = "OSR3"
        self.blocks, self.side, self.prefix = BLOCKS, SIDE, PREFIX
        self.pixels, self.length = PIXELS*5, LENGTH
        self.common = b"OSR3", BLOCKS, 640, 480, spec.calib_id, spec.epoch
        self.tail = ((spec.flags, 6, 9, 5), (spec.flags | 1, 6, 9, 5))
        self.filled = (ct.c_uint8*BLOCKS)()
        self.scratch = (ct.c_uint8*self.pixels)()
        self.net = connect()

    def push(self, packet, addr, now=None):
        if now is None:
            now = time.perf_counter()
        if not math.isfinite(now):
            self._reject("invalid_clock")
            return
        self.expire(now)
        if addr != wire.SOURCE:
            self.counts["foreign"] += 1
            return
        if len(packet) != LENGTH:
            self._reject("size")
            return
        tag, seq, i, count, w, h, cal, epoch, skew, crc, flags, frac, step, ver = wire.HEAD.unpack_from(packet)
        end = i == BLOCKS-1
        if (i >= BLOCKS or (tag, count, w, h, cal, epoch) != self.common or abs(skew) > 1
                or (flags, frac, step, ver) != self.tail[end] or (not end and crc)):
            self._reject("metadata")
            return
        if self.current != seq and not self._start(seq, skew, now):
            return
        if self.skew != skew:
            self._reject("inconsistent")
            return
        if end and (any(packet[96:PREFIX]) or any(packet[LAST_END:])):
            self._reject("tail_padding")
            return
        coded = bytes(packet[PREFIX:LAST_END if end else LENGTH])
        if self.net.pg_osr3_unpack(coded, len(coded), self.scratch, len(self.scratch)):
            self._reject("reserved_symbol")
            return
        size = LAST_PIXELS*5 if end else self.pixels
        dest = ct.addressof(self.packed) + i*self.pixels
        side = bytes(packet[32:96 if end else PREFIX])
        if self.filled[i]:
            same = (crc == self.crc and side == self.terminal if end else
                    side == ct.string_at(ct.addressof(self.points) + i*SIDE, SIDE))
            # Canonical code and both zero pads were checked above. Comparing
            # restored pixels is equivalent to comparing the exact encoded bits.
            if not same or ct.string_at(dest, size) != ct.string_at(self.scratch, size):
                self._reject("conflict")
            else:
                self.counts["duplicate"] += 1
            return
        ct.memmove(dest, self.scratch, size)
        if end:
            self.crc, self.terminal = crc, side
        else:
            ct.memmove(ct.addressof(self.points) + i*SIDE, side, SIDE)
        self.filled[i] = 1
        self.remaining -= 1
        self.next_index = i+1
        if not self.remaining:
            return self._finish(now)

    def span(self, ptr, n):
        start = self.next_index
        n = min(n, BLOCKS-1-start, self.remaining-1)
        if self.current is None or n <= 0 or start <= 0:
            return 0
        used = self.net.pg_osr3_span(ptr, n, self.expected, start, self.t0, self.timeout,
                                      self.packed, len(self.packed), self.points, SIZE,
                                      self.filled, BLOCKS)
        self.next_index += used
        self.remaining -= used
        return used


class Publisher(compact.Publisher):
    protocol = "OSR3"

    def __init__(self, spec, grid, key):
        isolated_input.Publish.__init__(self, spec, grid, key)
        self.dec = Decoder(spec, grid, key)


def publisher(spec, grid, key, reader):
    if reader not in queued_reader.PROFILE:
        raise ValueError("unsupported OSR3 reader")
    if reader == "direct":
        return Publisher(spec, grid, key)
    source = queue_epoch.Recoverable if reader == "iocp" else queued_reader.Queued

    class Buffered(source, Publisher):
        pass

    rx = Buffered(spec, grid, key, reader)
    if not isinstance(rx.dec, Decoder) or type(rx).accept is not compact.Publisher.accept:
        raise RuntimeError("decoder changed")
    return rx


def versions(reader):
    return dict(compact.versions(reader, "OSR2"), transport="OSR3", osr3=version())


if __name__ == "__main__":
    print("verified", LIBRARY.name, build()["library"])
