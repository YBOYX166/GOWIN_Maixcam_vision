"""Bounded synthetic sender. No sockets or compilation on import."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import os
from pathlib import Path
from queue import Full, Queue
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter as clock

from mixed import (FIRST, HISTORY, PERIODS, QUOTA, REPLAY, TOTAL, Images, carrier,
                   codec, control, damage, native, np, order, require, w)
import native_source
from geometry_v11.v20.cadence import ingress
from walk import describe, rates


HOST = "127.0.0.1"
STEP = 3024*750/94_400_000
SERVICE = 1418/125_000_000
SHORT = REPLAY+13
STATUS = REPLAY+PERIODS-1
FULL = STATUS+12
MAXIMUM = TOTAL+QUOTA
SOURCE = Path(__file__).resolve().with_name("loopback_pacer.cpp")


class Span(ct.Structure):
    _fields_ = [(k, ct.c_double) for k in ("anchor", "first", "last", "worst_lag", "worst_send")]
    _fields_ += [("calls", ct.c_uint32), ("packets", ct.c_uint32)]


def paths():
    dll = native.TARGET / ("mixed_local_"+native.digest(SOURCE)[:20]+".dll")
    return dll, dll.with_suffix(".sha256")


def build():
    """Explicit local host builds only. No delivery, queue or socket is started."""
    require(os.name == "nt" and ct.sizeof(ct.c_void_p) == 8
            and native.TARGET.resolve() == native.TARGET, "win64_local_only")
    native_source.build()
    ingress.build()
    dll, tag = paths()
    if not dll.exists() and not tag.exists():
        gcc = Path(os.environ.get("PG200_MINGW", "D:/computer/mingw64/bin")) / "g++.exe"
        with TemporaryDirectory(dir=native.TARGET) as tmp:
            out = Path(tmp) / dll.name
            subprocess.run([gcc, "-std=c++17", "-O3", "-Werror", "-Wall", "-Wextra",
                            "-static", "-shared", "-Wl,--no-insert-timestamp", SOURCE,
                            "-lws2_32", "-o", out], check=True, timeout=120,
                           env=dict(os.environ, TMP=tmp, TEMP=tmp, TMPDIR=tmp),
                           creationflags=subprocess.CREATE_NO_WINDOW)
            require(paths() == (dll, tag), "changed_source")
            out.rename(dll)
            with tag.open("x", encoding="ascii") as file:
                file.write(native.digest(dll)+"\n")
    pacer()
    return native.digest(dll)


def pacer():
    dll, tag = paths()
    require(os.name == "nt" and ct.sizeof(Span) == 48 and dll.resolve() == dll
            and tag.resolve() == tag and dll.is_file() and tag.is_file()
            and native.digest(dll) == tag.read_text("ascii").strip(), "build_loopback_first")
    lib = ct.CDLL(str(dll))
    p, u = ct.c_void_p, ct.c_uint32
    lib.emit_local.argtypes = [ct.c_uint64, ct.c_uint16, ct.c_uint16, p, u, p, u,
                               ct.c_char_p, u, ct.c_double, ct.POINTER(Span)]
    lib.emit_local.restype = ct.c_int
    return lib


def validate(tx, rx):
    require(tx[0] == rx[0] == HOST and tx != rx and
            all(type(p) is int and 0 < p < 65536 for p in (tx[1], rx[1])), "loopback_only")


def plan(seq, full, clean):
    require(1 <= seq <= (FULL if full else SHORT), "source_limit")
    k = seq-REPLAY
    wire = carrier(k, 0)
    drops, flips, edits = ((), (), ()) if clean else damage("mixed", k, wire)
    require(not edits, "unexpected_edit")
    status = STATUS if full else SHORT
    reply = control(seq, seq == status) if seq in (FIRST-1, status) else b""
    return wire, drops, flips, reply


@lru_cache(maxsize=8)
def positions(wire):
    # Copy each contiguous OSH4/OLX1 span just once from the strided ABI
    # store. No advanced-indexed full-frame NumPy temporary.
    spans, history = [], []
    begin = 0
    for pos, index in enumerate(wire):
        if index < 0:
            if begin < pos:
                spans.append((begin, pos, wire[begin]))
            history.append(pos)
            begin = pos+1
    if begin < len(wire):
        spans.append((begin, len(wire), wire[begin]))
    return spans, history


def update_digest(digest, rows, dropped):
    first = 0
    for i in dropped:
        if first < i:
            digest.update(rows[first:i])
        first = i+1
    if first < len(rows):
        digest.update(rows[first:])


@dataclass(frozen=True)
class Expected:
    seq: int
    proof: tuple
    holes: tuple
    packed: bytes
    still: tuple | None


class Source:
    def __init__(self, grid_crc, full, clean):
        self.lib = pacer()
        self.full, self.clean = full, clean
        self.periods = FULL if full else SHORT
        self.images = Images(grid_crc)
        self.images.tx = native_source.NativeSender(self.images.tx)
        self.history = self.images.history()
        self.buffers = [np.empty((MAXIMUM, w.LENGTH), np.uint8) for _ in range(2)]
        self.expected = Queue(maxsize=3)
        self.peak = self.ohx = 0
        self.lost, self.holes = Counter(), Counter()
        self.digest = sha256()

    def prepare(self, seq):
        start = clock()
        wire, drops, flips, reply = plan(seq, self.full, self.clean)
        rows = self.buffers[seq % 2][:len(wire)]
        proof = self.images.prepare(seq)
        spans, history = positions(wire)
        for a, b, index in spans:
            rows[a:b] = self.images.tx.packets[index:index+b-a]
        for pos in history:
            packet = next(self.history)
            slot, at = divmod(self.ohx, codec.TOTAL)
            ordinal = order.ordinal(at)
            require(self.ohx == (seq-REPLAY)*QUOTA+(~wire[pos]) and
                    w.HEAD.unpack_from(packet)[1:3] == (FIRST+slot, ordinal), "source_order")
            rows[pos] = np.frombuffer(packet, np.uint8)
            if pos in drops or pos in flips:
                self.holes[slot] += int(ordinal % codec.N != codec.K)
            self.ohx += 1
        omitted = bytearray(len(wire))
        holes = []
        for pos in drops:
            omitted[pos] = 1
            idx = wire[pos]
            if 0 <= idx < w.LIVE:
                holes.append(idx)
            self.lost["history" if idx < 0 else "original" if idx < w.LIVE else "parity"] += 1
        for pos in flips:
            require(wire[pos] < 0 and not omitted[pos], "wrong_crc_target")
            rows[pos, -1] ^= 1
            self.lost["history_crc"] += 1
        update_digest(self.digest, rows, drops)
        self.digest.update(reply)
        expected = Expected(seq, proof, tuple(holes), self.images.packed.tobytes(),
                            self.images.proofs.get(seq))
        return rows, omitted, reply, expected, clock()-start

    def launch(self, tx, target, stop, deadline):
        sender = tx.getsockname()
        validate(sender, target)
        require(tx.getpeername() == target and not tx.getblocking(), "connected_local_required")
        stamps, preparation = [], []
        with ThreadPoolExecutor(1, "mixed-prepare") as pool:
            job = pool.submit(self.prepare, 1)
            for seq in range(1, self.periods+1):
                rows, omitted, reply, expected, elapsed = job.result(timeout=.8)
                require(not stop.is_set() and clock() < deadline, "stopped_or_expired")
                if seq < self.periods:
                    job = pool.submit(self.prepare, seq+1)
                preparation.append(elapsed*1000)
                # Never slow the source to wait for a late receiver.
                try:
                    self.expected.put_nowait(expected)
                except Full as exc:
                    raise ValueError("verification_backlog") from exc
                self.peak = max(self.peak, self.expected.qsize())
                due = stamps[-1].anchor+STEP if stamps else clock()+.015
                span = Span()
                rc = self.lib.emit_local(tx.fileno(), sender[1], target[1], rows.ctypes.data,
                                         rows.nbytes, native.address(omitted), len(rows), reply,
                                         len(reply), due, ct.byref(span))
                if rc:
                    raise OSError(rc, "loopback pacing")
                require(due <= span.anchor <= span.first <= span.last and
                        span.packets == len(rows)-sum(omitted)+int(bool(reply)), "sender_clock_or_count")
                stamps.append(span)
        require(self.ohx == (HISTORY if self.full else (SHORT-REPLAY+1)*QUOTA),
                "history_budget")
        if self.full:
            require(next(self.history, None) is None, "extra_history")
        origin = stamps[0].anchor
        return dict(periods=self.periods, packets=sum(t.packets for t in stamps),
                    calls=sum(t.calls for t in stamps), max_grant=40, target_hz=1./STEP,
                    spacing_s=SERVICE, rates=rates([t.anchor for t in stamps]),
                    prepared_ms=describe(preparation),
                    span_ms=describe([(t.last-t.first)*1000 for t in stamps]),
                    grant_late_ms=describe([t.worst_lag*1000 for t in stamps]),
                    slowest_send_ms=describe([t.worst_send*1000 for t in stamps]),
                    schedule_drift_ms=describe([(t.anchor-origin-i*STEP)*1000
                                                for i,t in enumerate(stamps)]),
                    ohx1_before_loss=self.ohx, losses=dict(self.lost), expected_peak=self.peak,
                    wire_sha256=self.digest.hexdigest()), stamps
