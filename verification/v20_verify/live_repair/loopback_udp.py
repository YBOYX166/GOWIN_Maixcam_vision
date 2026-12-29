"""Windows loopback integration for synthetic OSH4 + OLX1 + OHX1.

Default: describe the bounded test without opening ports. --build compiles
host helpers only. --run uses two temporary 127.0.0.1 UDP ports and IOCP.
The short test checks one private image and *requires* premature sealing to
fail. --run --full requires all eight original images after the normal Join.
The diagnostic OHA4 payloads are simulated. No board, display or measurement.
"""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from hashlib import sha256
import json
import os
import socket
from threading import Event
from time import perf_counter as clock
from zlib import crc32

from loopback_source import (FIRST, FULL, HOST, MAXIMUM, REPLAY, SHORT, STEP,
                             Images, Source, build, describe, ingress, native, np, plan,
                             rates, require, validate, w)
from mixed import ExpressDuplex, Observed, PERIOD, PROFILE, SLOTS, prepare_history, room, warp
from geometry_v11 import queued_reader as qr
from geometry_v11.v20.live_repair import Receipt


# At 42 Hz a full 2,022-packet carrier consumes a 4,096-entry ring
# in <49 ms. Match the deployed reader's capacity, not its deadline.
CAPACITY = qr.CAP
UDP_SEND_MSG_SIZE = 2  # Windows UDP segmentation, as in cadence/source.py
CELL = np.dtype([("time", "<f8"), ("size", "<u4"), ("peer", "<u4"), ("data", "u1", 1440)])


def description(full=False, clean=False):
    count = FULL if full else SHORT
    packets = lost = corrupt = controls = 0
    for seq in range(1, count+1):
        wire, drops, flips, reply = plan(seq, full, clean)
        lost += len(drops)
        corrupt += len(flips)
        packets += len(wire)-len(drops)
        controls += int(bool(reply))
    return dict(host=HOST, ports="ephemeral", device=False, firmware=False, display=False,
                authorized=False, data="synthetic", full=full, clean=clean, carriers=count,
                period_ms=STEP*1000, target_hz=1/STEP, max_data_packets_per_slot=MAXIMUM,
                planned_drops=lost, crc_flips=corrupt, controls=controls,
                planned_datagrams=packets+controls, expected_release=SLOTS if full else 0,
                expected_rejection=None if full else "incomplete")


@contextmanager
def sockets():
    require(os.name == "nt", "win64_only")
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as rx, \
            socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as tx:
        rx.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4*1024*1024)
        tx.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 512*1024)
        for s in (rx, tx):
            s.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            s.bind((HOST, 0))
        validate(tx.getsockname(), rx.getsockname())
        tx.connect(rx.getsockname())
        tx.setsockopt(socket.IPPROTO_UDP, UDP_SEND_MSG_SIZE, w.LENGTH)
        tx.setblocking(False)
        yield rx, tx


class Collector(qr.Session):
    """Use the verified IOCP pump and its production ring size."""
    def __init__(self, lib, rx, tx):
        peer = tx.getsockname()
        validate(peer, rx.getsockname())
        require(tx.getpeername() == rx.getsockname() and CELL.itemsize == native.STRIDE,
                "wrong_local_pair")
        self.lib, self.mode, self.stats = lib, "iocp", {}
        self.get = lib.queue_take
        self.p = lib.queue_open(rx.fileno(), 0x7f000001, peer[1], CAPACITY, qr.DEPTH)
        if not self.p:
            raise OSError("IOCP open")


def digest_batch(digest, cells, scratch):
    """Keep the exact UDP order, excluding ABI stamps and per-row padding."""
    lengths = cells["size"]
    require(np.all(cells["peer"] == 1) and np.all((lengths == w.LENGTH) | (lengths == 44)),
            "foreign_or_wrong_length")
    rows = scratch[:len(cells)]
    rows[:] = cells["data"][:, :w.LENGTH]
    first = 0
    for i in np.flatnonzero(lengths == 44):
        if i > first:
            digest.update(rows[first:i])
        digest.update(rows[i, :44])
        first = int(i)+1
    if first < len(rows):
        digest.update(rows[first:])


class Captured(Observed):
    """The next exposure can start in the same native read as a delivery."""
    receipt = None

    def _finish(self, now, fixed=()):
        frame = super()._finish(now, fixed)
        if frame is not None:
            require(self.receipt is None and not frame.full, "overlapping_delivery")
            self.receipt = self.last_delivery
        return frame


class Oracle(Images):
    def __init__(self, noise):
        self.noise = noise.copy()
        self.proofs = {}


class Audit:
    def __init__(self, source, d):
        self.source, self.d, self.h = source, d, d.reserve[0]
        self.pixels = Oracle(source.images.noise)
        self.digest = sha256()
        self.scratch = np.empty((native.BATCH, w.LENGTH), np.uint8)
        self.events, self.batch_ms, self.audit_ms, self.dequeue_ms = [], [], [], []
        self.count = self.outputs = self.slots = self.private = 0
        self.last = 0.
        self.job = None

    def live(self, frame):
        expected = self.source.expected.get_nowait()
        dec = self.d.live
        seq = len(self.events)+1
        require(frame.seq == expected.seq == seq and frame.profile == self.d.binding
                and (frame.tick, frame.dt, frame.line_l, frame.line_r, frame.segment)
                == (round(PERIOD*seq), 0, 865, 865, 0)
                and (frame.crc, frame.invalid, frame.excluded, frame.commit_ticks) == expected.proof
                and dec.receipt == Receipt(seq, frame.tick, frame.crc, 0, expected.holes)
                and dec.verified == expected.packed, "live_byte_or_stamp_mismatch")
        if expected.still is not None:
            self.pixels.proofs[seq] = expected.still
        dec.receipt = dec.verified = None

    def consume(self, buf, n, taken):
        cells = np.frombuffer(buf, CELL, count=n)
        times = cells["time"]
        require(self.last <= times[0] <= times[-1] <= taken+.002 and
                np.all(times[:-1] <= times[1:]), "iocp_clock")
        self.last = float(times[-1])
        self.count += n
        self.dequeue_ms.append((taken-self.last)*1000)
        # seal() can retire the pending list inside this very batch.
        pending = tuple(self.h.pending)
        start = clock()
        frames = self.d.batch(buf, n)
        decoded = clock()
        self.batch_ms.append((decoded-start)*1000)
        digest_batch(self.digest, cells, self.scratch)
        current = None
        for frame in frames:
            if frame.full:
                require(self.source.full and not self.d.failure and self.h.phase == "completed"
                        and self.d.staged["verified"] == 1 and frame.profile == self.d.binding
                        and self.d.records[0]["join"] == dict(live=8, matched=8, complete=1),
                        "premature_still")
                self.pixels.check_pixels(frame, FIRST+self.outputs)
                self.outputs += 1
            else:
                require(current is None and frame.first_s <= frame.complete_s <= taken+.002,
                        "batch_live_order")
                self.live(frame)
                current = frame
        slots = self.h.pending or pending
        if self.slots < len(slots):
            slot = slots[self.slots]
            if slot and slot.job is not None:
                self.pixels.check_slot(slot, FIRST+self.slots)
                if not self.source.full:
                    self.job = slot.job
                self.slots += 1
        if self.job is not None and self.job.done():
            self.pixels.check_pixels(self.job.result()[0], FIRST)
            self.private += 1
            self.job = None
        done = clock()
        self.audit_ms.append((done-decoded)*1000)
        if current is not None:
            self.events.append((current.first_s, current.complete_s, taken, decoded, done))
            require(done-current.complete_s < .120, "expired_callback")
            if len(self.events) % 8 == 0:
                room()
        if self.d.failure:
            require(not self.source.full and len(self.events) == SHORT
                    and self.d.failure == "incomplete", ("transport_failed", self.d.failure))

    def finish(self, tx, stats, spans):
        d, h, src = self.d, self.h, self.source
        require(len(self.events) == src.periods == len(spans) and src.expected.empty()
                and d.live.counts["live"] == src.periods and not d.live.counts["aborted"]
                and d.live.counts["repaired_packets"] == src.lost["original"]
                and d.mixed > 0 and d.staged["begun"] == 1
                and d.staged["ohx_datagrams"] == src.ohx-src.lost["history"]
                and h.stats["erasure"] == src.lost["history_crc"]
                and h.stats["recovered"] == sum(src.holes[i] for i in range(self.slots)),
                "delivery_accounting")
        require(tx["packets"] == stats["packets"] == self.count
                and not stats["partial"] and not stats["unexpected"]
                and self.digest.hexdigest() == tx["wire_sha256"], "changed_udp_stream")
        receipt, = d.records
        if src.full:
            require(not d.failure and h.phase == "completed" and self.outputs == self.slots == SLOTS
                    and d.staged["sealed"] == d.staged["verified"] == 1 and not d._release
                    and (receipt["generation"], receipt["fence"], receipt["first"], receipt["last"])
                    == (1, FIRST-1, FIRST, REPLAY-1) and len(d.ends) == SLOTS
                    and receipt["crc"] == [self.pixels.proofs[i][0] for i in range(FIRST, REPLAY)]
                    and receipt["arm_s"] <= receipt["first_packet_s"] <= receipt["wire_end_s"]
                    <= receipt["seal_s"] <= receipt["decoded_s"] <= d.ends[0][-1]
                    and d.ends[-1][-1] == receipt["released_s"]
                    and all(b[-1]-a[-1] >= .005 for a,b in zip(d.ends, d.ends[1:])), "seal_or_join")
        else:
            require(d.failure == "incomplete" and h.phase == "rejected" and
                    self.slots == self.private == 1 and not self.outputs and not d.ends
                    and not d.staged["verified"] and not d._release, "partial_history_accepted")
        first, received, taken, decoded, audited = np.array(self.events).T
        send = np.array([s.first for s in spans])
        require(np.all(send <= first+.002), "sender_clock")
        def ms(values):
            return describe((1000*values).tolist())
        return dict(exact_live=len(self.events), exact_history_slots=self.slots,
                    private_checked=self.private, released_checked=self.outputs,
                    udp_sha256=self.digest.hexdigest(), history_error=d.failure, join=receipt.get("join"),
                    mixed_batches=d.mixed, decoder=dict(d.live.counts), fec=dict(h.stats),
                    receive_rates=rates(received), audited_rates=rates(audited),
                    ms_p50_p95_max=dict(send_to_first=ms(first-send), ingress=ms(received-first),
                        delivery_queue=ms(taken-received), receive_to_decode=ms(decoded-received),
                        receive_to_audit=ms(audited-received), send_to_audit=ms(audited-send),
                        queue_last_packet=describe(self.dequeue_ms), batch=describe(self.batch_ms),
                        audit_batch=describe(self.audit_ms)),
                    seal_to_join_ms=(1000*(receipt["decoded_s"]-receipt["seal_s"])
                                     if src.full else None),
                    join_to_last_release_ms=(1000*(receipt["released_s"]-receipt["decoded_s"])
                                             if src.full else None))


def receive(rx, tx, lib, source, decoder):
    audit = Audit(source, decoder)
    buf, stop = native.Buffer(), Event()
    deadline = clock()+6.
    collector = Collector(lib, rx, tx)
    try:
        with ThreadPoolExecutor(1, "mixed-local-send") as pool:
            flight = pool.submit(source.launch, tx, rx.getsockname(), stop, deadline)
            sent = None
            try:
                while clock() < deadline:
                    n = collector.read(buf)
                    taken = clock()
                    if n < 0:
                        raise OSError(-n, "IOCP read")
                    if n:
                        audit.consume(buf, n, taken)
                    else:
                        decoder.expire(taken)
                    if sent is None and flight.done():
                        sent, spans = flight.result()
                    if sent is not None and audit.count >= sent["packets"]:
                        break
                else:
                    raise TimeoutError("loopback deadline")
            finally:
                stop.set()
    finally:
        peak = collector.close()
    require(peak < CAPACITY, "iocp_ring_full")
    return dict(source=sent, iocp=dict(peak=peak, capacity=CAPACITY, **collector.stats),
                receiver=audit.finish(sent, collector.stats, spans))


def run(*, allow_udp=False, full=False, clean=False):
    require(allow_udp is True, "explicit_run_required")
    require(os.name == "nt", "win64_only")
    room()
    lib = ingress.library()
    grid = np.repeat(np.stack([warp.X*16, warp.Y*16], axis=-1)[:, :, None],
                     2, axis=2).astype("<i2").tobytes()
    source = Source(crc32(grid), full, clean)
    with sockets() as (rx, tx):
        profile = replace(PROFILE, peer=tx.getsockname())
        d = ExpressDuplex(profile, grid, sha256(grid).hexdigest(), visits=1)
        try:
            prepare_history(d.reserve, 1)
            live = Captured(profile, timeout=d.live.timeout)
            live.lib = d.live.lib
            d.live = live
            room()
            evidence = receive(rx, tx, lib, source, d)
        finally:
            d.close()
    spec = description(full, clean)
    require(evidence["source"]["packets"] == spec["planned_datagrams"], "plan_mismatch")
    return dict(**spec, udp_executed=True, peak_mib=room(), **evidence)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--build", action="store_true", help="build Win64 host DLLs, no traffic")
    action.add_argument("--run", action="store_true", help="send to an ephemeral local pair only")
    parser.add_argument("--full", action="store_true", help="complete a synthetic 8-frame burst")
    parser.add_argument("--clean", action="store_true", help="control without deliberate damage")
    args = parser.parse_args()
    if args.build:
        result = dict(udp_executed=False, pacer_sha256=build())
    elif args.run:
        result = run(allow_udp=args.run, full=args.full, clean=args.clean)
    else:
        result = dict(udp_executed=False, **description(args.full, args.clean))
    print(json.dumps(result, allow_nan=False, indent=2))
