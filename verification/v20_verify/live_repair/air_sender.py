"""Synthetic three-stop source for the connected IPv4 loopback pacer.

Run launch() on a dedicated sender thread. Only that thread publishes audit
snapshots. A single prefetch worker owns TripleSource.prepare/emit. The
receiver calls consume() after native validation and authorize() on demand.
Nothing binds a socket, builds a DLL or sends a packet on import.
"""
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
from dataclasses import dataclass, replace
from hashlib import sha256
from queue import Empty, Full, Queue
from time import perf_counter as clock

import loopback_source as local
from triple_source import Carrier, PERIOD, SEED, TOTAL, TripleSource, np, require, w


MAX_POSES = 576
IN_FLIGHT = 3
_EMPTY = np.empty((0, w.LENGTH), dtype="u1")
_EMPTY.flags.writeable = False


@dataclass(frozen=True)
class _Expected:
    carrier: Carrier
    packed: bytes


def _expand(rows, carrier, history):
    """Undo emit's compaction in the same bank, retaining native slot times.

    Move runs from the end. Contiguous memoryview assignment is overlap
    safe and needs no full-size NumPy temporary. Even a skipped slot has
    a real packet because emit_local checks all headers before applying omit.
    """
    wire, drops = carrier.wire, carrier.drops
    n = len(wire)
    require(rows.shape == (n, w.LENGTH) and rows.dtype == np.uint8
            and rows.flags.c_contiguous and drops == tuple(sorted(set(drops)))
            and (not drops or 0 <= drops[0] <= drops[-1] < n), "air_schedule")
    omit = bytearray(n)
    raw = memoryview(rows).cast("B")
    end = n
    for shift in range(len(drops), 0, -1):
        pos = drops[shift-1]
        begin = pos+1
        if begin < end:
            raw[begin*w.LENGTH:end*w.LENGTH] = raw[(begin-shift)*w.LENGTH:(end-shift)*w.LENGTH]
        index = wire[pos]
        if index >= 0:
            rows[pos] = carrier.rows[index]
        else:
            packet = history.pop(~index)
            require(packet is not None and len(packet) == w.LENGTH, "omitted_history")
            raw[pos*w.LENGTH:begin*w.LENGTH] = packet
        omit[pos] = 1
        end = pos
    require(not history, "extra_omitted_history")
    return omit


class AirSource(TripleSource):
    def __init__(self, seed=SEED, *, fault="burst", sender=None):
        super().__init__(seed, fault=fault, sender=sender)
        self.buffers = (self._out, np.empty_like(self._out))
        self.expected = Queue(maxsize=IN_FLIGHT)
        self._published = self.peak = 0
        self._erased = {}
        self.digest = sha256()

    def _history(self, row, c, local):
        super()._history(row, c, local)
        # emit() advances the codeword cursor even when a packet is omitted.
        # Save just these few rows before emit reuses their destination.
        if local in self._erased:
            self._erased[local] = row.tobytes()

    def _prepare_air(self, seq, pose):
        start = clock()
        c = self.prepare(seq, pose)
        self._out = self.buffers[(seq-1) & 1]
        self._erased = {~c.wire[i]: None for i in c.drops if c.wire[i] < 0}
        compact = self.emit(c)
        self.digest.update(compact)
        self.digest.update(c.control)
        rows = self._out[:len(c.wire)]
        omitted = _expand(rows, c, self._erased)
        require(len(compact) == len(rows)-sum(omitted) and
                w.HEAD.unpack_from(c.rows[w.LIVE-1])[-4:] == c.proof, "air_payload")
        return rows, omitted, replace(c, rows=_EMPTY), clock()-start

    def _publish(self, c):
        # Called after the worker has finished and BEFORE it can mutate packed
        # again. Count snapshots being compared as well as those in the FIFO.
        require(c.seq == self._sent == self._published+1 and not len(c.rows), "air_order")
        outstanding = c.seq-self._checked
        require(1 <= outstanding <= IN_FLIGHT, "verification_backlog")
        try:
            self.expected.put_nowait(_Expected(c, self.optics.packed.tobytes()))
        except Full as exc:
            raise ValueError("verification_backlog") from exc
        self._published = c.seq
        self.peak = max(self.peak, outstanding)

    def consume(self, seq, packed, receipt):
        """Single consumer, fail closed on the first missing or invalid frame.

        Compare independent bytes after decoding. The returned carrier has no
        borrowed packet data. BatchFeed checks all four Frame proof fields.
        """
        require(seq == self._checked+1, "air_delivery_order")
        try:
            expected = self.expected.get_nowait()
        except Empty as exc:
            raise ValueError("unpublished_live") from exc
        try:
            c = expected.carrier
            require(c.seq == seq and receipt is not None and
                    (receipt.seq, receipt.tick, receipt.crc, receipt.segment, receipt.recovered)
                    == (seq, round(seq*PERIOD), c.proof[0], 0, c.holes), "live_byte_or_proof")
            require(packed is not None and expected.packed ==
                    (packed if isinstance(packed, (bytearray, bytes))
                     else memoryview(packed).cast("B")), "live_byte_or_proof")
        finally:
            del expected
            self.expected.task_done()
        self.counts["checked_live"] += 1
        self._checked = seq
        return c

    @staticmethod
    def _pacer():
        return local.pacer()

    def launch(self, tx, target, stop, deadline, poses):
        """Use only a preconnected nonblocking 127.0.0.1 socket pair.

        The caller prepares templates and runs the receiver independently.
        The full walk has 576 poses. Shorter bounded sequences are useful for
        transport tests. No waiting for queue space or receiver progress.
        """
        sender = tx.getsockname()
        local.validate(sender, target)
        require(len(sender) == len(target) == 2 and tx.getpeername() == target
                and not tx.getblocking(), "connected_local_required")
        periods = len(poses)
        require(2 <= periods <= MAX_POSES and self._cursor == self._published == 0,
                "air_source_limit")

        def active():
            remaining = deadline-clock()
            require(not stop.is_set() and remaining > 0, "stopped_or_expired")
            return remaining

        active()
        lib = self._pacer()
        stamps, prepared, snapshots = [], [], []
        with ThreadPoolExecutor(1, "air-prepare") as pool:
            job = pool.submit(self._prepare_air, 1, poses[0])
            for seq in range(1, periods+1):
                rows, omitted, c, elapsed = job.result(timeout=min(.8, active()))
                active()
                start = clock()
                self._publish(c)
                snapshots.append((clock()-start)*1000)
                prepared.append(elapsed*1000+snapshots[-1])
                if seq < periods:
                    job = pool.submit(self._prepare_air, seq+1, poses[seq])
                active()
                # The native anchor is the actual start of this carrier.
                # Drift remains cumulative, even after late preparation.
                due = stamps[-1].anchor+local.STEP if stamps else clock()+.015
                span = local.Span()
                rc = lib.emit_local(tx.fileno(), sender[1], target[1], rows.ctypes.data,
                                    rows.nbytes, local.native.address(omitted), len(rows),
                                    c.control, len(c.control), due, ct.byref(span))
                if rc:
                    raise OSError(rc, "loopback pacing")
                require(due <= span.anchor <= span.first <= span.last <= deadline
                        and span.packets == len(rows)-sum(omitted)+int(bool(c.control)),
                        "sender_clock_or_count")
                stamps.append(span)

        stats = self.counts
        packets = sum(t.packets for t in stamps)
        losses = {k: stats["lost_"+k] for k in ("original", "parity", "history")
                  if stats["lost_"+k]}
        require(self._published == self._sent == periods and
                packets == stats["data_sent"]+stats["controls"] and
                stats["data_sent"]+sum(losses.values()) == periods*TOTAL+stats["ohx1"],
                "air_accounting")
        origin = stamps[0].anchor
        describe = local.describe
        return dict(periods=periods, packets=packets, calls=sum(t.calls for t in stamps),
                    max_grant=40, target_hz=1./local.STEP, spacing_s=local.SERVICE,
                    rates=local.rates([t.anchor for t in stamps]),
                    prepared_ms=describe(prepared), snapshot_ms=describe(snapshots),
                    span_ms=describe([(t.last-t.first)*1000 for t in stamps]),
                    grant_late_ms=describe([t.worst_lag*1000 for t in stamps]),
                    slowest_send_ms=describe([t.worst_send*1000 for t in stamps]),
                    schedule_drift_ms=describe([(t.anchor-origin-i*local.STEP)*1000
                                                for i, t in enumerate(stamps)]),
                    ohx1_before_loss=stats["ohx1"], losses=losses,
                    expected_peak=self.peak, wire_sha256=self.digest.hexdigest()), stamps
