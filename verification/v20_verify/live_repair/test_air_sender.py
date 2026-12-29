"""Offline sender checks. No real socket or native library is opened."""
import ctypes as ct
from dataclasses import replace
from hashlib import sha256
from threading import Event
from time import perf_counter
from types import SimpleNamespace
import unittest
from zlib import crc32

from air_sender import AirSource, IN_FLIGHT, _Expected, _expand, local
from packet_walk import Sender, repair, room
from triple_source import PERIOD, TOTAL, np, order, w


class _Offline(AirSource):
    def _pacer(self):
        return self.sink


def scene():
    source = _Offline(sender=Sender())
    pose = (source.left.angles[0], 0)
    source.templates([pose])
    return source, pose


FROM = (local.HOST, 50101)
TO = (local.HOST, 50102)


def endpoint():
    return SimpleNamespace(getsockname=lambda: FROM, getpeername=lambda: TO,
                           getblocking=lambda: False, fileno=lambda: -1)


class Air(unittest.TestCase):
    def setUp(self):
        room()

    def tearDown(self):
        room()

    def test_reinsert_at_edges_and_across_interleaved_runs(self):
        wire = (0, 1, ~0, 2, ~1, 3, 4, 5, 6)
        rows = np.random.default_rng(811).integers(0, 256, (len(wire), w.LENGTH), "u1")
        original = rows[[j for j, value in enumerate(wire) if value >= 0]]
        for lost in ((), (0,), (8,), (1, 2, 3, 4), (0, 1, 4, 6, 8), tuple(range(9))):
            carrier = SimpleNamespace(wire=wire, drops=lost, rows=original)
            history = {~wire[i]: rows[i].tobytes() for i in lost if wire[i] < 0}
            work = np.zeros_like(rows)
            kept = [i for i in range(len(wire)) if i not in lost]
            work[:len(kept)] = rows[kept]
            mask = _expand(work, carrier, history)
            self.assertEqual(mask, bytearray(i in lost for i in range(len(wire))))
            self.assertFalse(history)
            np.testing.assert_array_equal(work, rows)

    def test_issued_snapshot_and_unverified_cap(self):
        source, pose = scene()
        rows, _, first, _ = source._prepare_air(1, pose)
        source._publish(first)
        packed = source.optics.packed.tobytes()
        before = sha256(rows).digest()
        for seq in range(2, IN_FLIGHT+1):
            other, _, c, _ = source._prepare_air(seq, pose)
            source._publish(c)
            if seq == 2:
                self.assertFalse(np.shares_memory(rows, other))
                self.assertEqual(before, sha256(rows).digest())
        _, _, c, _ = source._prepare_air(IN_FLIGHT+1, pose)
        with self.assertRaisesRegex(ValueError, "verification_backlog"):
            source._publish(c)
        self.assertEqual(source.expected.qsize(), IN_FLIGHT)
        receipt = repair.Receipt(1, round(PERIOD), first.proof[0], 0, first.holes)
        self.assertIs(source.consume(1, bytearray(packed), receipt), first)
        self.assertEqual(source.expected.qsize(), IN_FLIGHT-1)
        self.assertEqual(first.rows.nbytes, 0)
        self.assertEqual(source.report()["counts"]["checked_live"], 1)

    def test_refuse_out_of_order_changed_bytes_or_wrong_receipt(self):
        source, pose = scene()
        _, _, c, _ = source._prepare_air(1, pose)
        packed = source.optics.packed.tobytes()
        receipt = repair.Receipt(1, round(PERIOD), c.proof[0], 0, c.holes)
        with self.assertRaisesRegex(ValueError, "unpublished_live"):
            source.consume(1, packed, receipt)
        source._publish(c)
        with self.assertRaisesRegex(ValueError, "air_delivery_order"):
            source.consume(2, packed, receipt)
        bad = bytearray(packed)
        bad[-1] ^= 1
        with self.assertRaisesRegex(ValueError, "live_byte_or_proof"):
            source.consume(1, bad, receipt)
        for field in (dict(seq=2), dict(tick=0), dict(crc=receipt.crc ^ 1),
                      dict(segment=1), dict(recovered=())):
            # A failed verification consumes the snapshot. Supply a fresh
            # test fixture for each independent bad receipt.
            source.expected.put_nowait(_Expected(c, packed))
            with self.assertRaisesRegex(ValueError, "live_byte_or_proof"):
                source.consume(1, packed, replace(receipt, **field))
            self.assertTrue(source.expected.empty())
        self.assertEqual((source._checked, source.counts["checked_live"]), (0, 0))

    def test_invalid_endpoint_and_stop_precede_pacer(self):
        source, pose = scene()
        stop = Event()
        for target in (FROM, (local.HOST, 0), (local.HOST, 50103), ("localhost", TO[1])):
            with self.assertRaises(ValueError):
                source.launch(endpoint(), target, stop, perf_counter()+10, (pose, pose))
        stop.set()
        with self.assertRaisesRegex(ValueError, "stopped_or_expired"):
            source.launch(endpoint(), TO, stop, perf_counter()+10, (pose, pose))
        self.assertEqual(source._cursor, 0)

    def test_prefetch_pacer_contract_and_mixed_stream_digest(self):
        source, pose = scene()
        digest = sha256()
        anchors, buffers = [], []

        def emit(fd, sender, peer, addr, size, mask, n, reply, length, due, result):
            # This stub inspects every scheduled row, including the rows the
            # native pacer skips. Reconstruct the audit image from the source
            # rows here only. No decoder correctness is inferred from this.
            seq = len(anchors)+1
            self.assertEqual((fd, sender, peer), (-1, FROM[1], TO[1]))
            self.assertEqual(source.expected.qsize(), 1)
            self.assertEqual(size, n*w.LENGTH)
            self.assertEqual(n, TOTAL if seq < 13 else local.MAXIMUM)
            if anchors:
                self.assertEqual(due, anchors[-1]+local.STEP)
            anchors.append(due+.00025)
            buffers.append(addr)
            rows = np.ctypeslib.as_array((ct.c_ubyte*size).from_address(addr)).reshape(n, w.LENGTH)
            omit = ct.string_at(mask, n)
            self.assertLessEqual(max(omit), 1)
            lost = tuple(i for i, bit in enumerate(omit) if bit)
            local.update_digest(digest, rows, lost)
            digest.update(reply)
            self.assertEqual(length, len(reply))
            self.assertEqual((length, reply[:4]), (44, b"OHA4") if seq == 4 else (0, b""))
            tags = np.ndarray((n,), "S4", rows, strides=(w.LENGTH,))
            ordinals = np.ndarray((n,), ">u2", rows, offset=8, strides=(w.LENGTH,))
            live = np.flatnonzero(tags == b"OSH4")
            np.testing.assert_array_equal(ordinals[live], np.arange(w.LIVE))
            self.assertEqual(np.count_nonzero(tags == b"OLX1"), TOTAL-w.LIVE)
            self.assertEqual(np.count_nonzero(tags == b"OHX1"), n-TOTAL)
            for i in lost:
                self.assertEqual(w.CRC.unpack_from(rows[i], w.LENGTH-4)[0], crc32(rows[i, :-4]))
            if seq == 13:
                self.assertEqual(lost, tuple(range(26, 56)))
                self.assertEqual([int(ordinals[i]) for i in lost if tags[i] == b"OHX1"],
                                 [order.ordinal(i) for i in range(5)])
            holes = tuple(int(ordinals[i]) for i in lost if tags[i] == b"OSH4")
            packed = rows[live, w.HEAD.size:-4].tobytes()
            receipt = repair.Receipt(seq, round(seq*PERIOD), crc32(packed), 0, holes)
            c = source.consume(seq, packed, receipt)
            self.assertEqual((c.drops, c.control), (lost, reply))
            self.assertEqual(c.proof, w.HEAD.unpack_from(rows[live[-1]])[-4:])
            if seq == 1:
                source.authorize(1, seq)
            span = ct.cast(result, ct.POINTER(local.Span)).contents
            span.anchor = anchors[-1]
            span.first = span.anchor+omit.index(0)*local.SERVICE
            span.last = span.anchor+n*local.SERVICE
            span.packets = n-len(lost)+int(bool(reply))
            span.calls = (span.packets+39)//40
            return 0

        source.sink = SimpleNamespace(emit_local=emit)
        try:
            summary, spans = source.launch(endpoint(), TO, Event(), perf_counter()+15, [pose]*14)
        finally:
            del source.sink
        self.assertEqual([s.anchor for s in spans], anchors)
        self.assertEqual(len(set(buffers)), 2)
        self.assertEqual(buffers[2:], buffers[:-2])
        self.assertEqual(summary["wire_sha256"], digest.hexdigest())
        self.assertEqual(summary["schedule_drift_ms"][-1], 3.25)
        self.assertEqual(summary["losses"]["history"], 5)
        self.assertEqual(summary["ohx1_before_loss"], 2*local.QUOTA)
        self.assertEqual(summary["packets"], source.counts["data_sent"]+1)
        self.assertEqual(source.commands, [(1, 1)])
        self.assertEqual(source.counts["checked_live"], 14)
        self.assertTrue(source.expected.empty())


if __name__ == "__main__":
    unittest.main()
