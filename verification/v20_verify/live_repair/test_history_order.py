"""Synthetic OHX1 frame. Exercise the real _Slot and in-place codec.repair.

This stops at reassembly. No camera calibration, image restore, arm, Join,
eight-exposure seal, frame release or measurement is simulated as successful.
"""
from pathlib import Path
import sys
from unittest import TestCase, main
from zlib import crc32

import history_order as order

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "compact"))
from reference import codewords, live, np, w
from geometry_v11.v20.compact import codec
from geometry_v11.v20.compact.receiver import _Slot


STAMP = (61, 39_569_872, 0, 865, 865)


def original():
    """Build only 12 synthetic rows at a time. Accumulate both real CRCs."""
    seq, tick, dt, ll, lr = STAMP
    rng = np.random.default_rng(417)
    rows = np.empty((12, w.WIDTH), w.DTYPE)
    full = compact = 0
    for stripe in range(codec.STRIPES):
        for raw, rect in (("raw_left", "left"), ("raw_right", "right")):
            rows[raw] = rng.integers(0, 256, rows.shape, dtype="u1")
            rows[rect] = rows[raw]
        rows["disp_q"] = 1500+stripe
        rows["conf"] = 0x82
        full = crc32(rows, full)
        compact = crc32(live(rows), compact)
        data = codewords(rows)[0]
        for col in range(codec.N):
            i = stripe*codec.N+col
            end = i >= codec.TOTAL-2
            parity = col == codec.K
            flags = 2 | (8 if parity else 0) | int(end)
            tail = (full, 0, 0, 550123) if end else (0, 0, 0, 0)
            head = w.HEAD.pack(b"OHX1", seq, i, codec.TOTAL, w.WIDTH, w.HEIGHT,
                               0x06000001, 3, tick, 10, dt, ll, lr, flags, 6, 21, 1, *tail)
            extra = codec.EXTRA.pack(1234, 1, seq, 0, 8, 0, compact if end else 0)
            word = np.bitwise_xor.reduce(data, axis=0) if parity else data[col]
            body = head+extra+word.tobytes()
            yield body+w.CRC.pack(crc32(body))


def tail(packet):
    return (*w.HEAD.unpack_from(packet)[-4:], codec.EXTRA.unpack_from(packet, w.HEAD.size)[-1])


def replay(stream, lost):
    """Mirror History._schedule at the first recoverable instant.

    A non-null job marks the immutable handoff. Subsequent packets still
    traverse _Slot.add, including late parity and a redundant certificate.
    """
    slot = _Slot(STAMP, 0.)
    ready = recovered = None
    for t, packet in enumerate(stream):
        if t in lost:
            continue
        view = memoryview(packet)
        i = w.HEAD.unpack_from(packet)[2]
        cert = tail(packet) if i >= codec.TOTAL-2 else None
        slot.add(i, view[codec.PREFIX:-4], cert, t)
        if not slot.left and slot.job is None:
            if slot.tail is None:
                raise AssertionError("unsealed_slot")
            recovered = codec.repair(slot.data, slot.seen)
            ready = t
            slot.job = object()
    return slot, ready, recovered


class Order(TestCase):
    def test_all_indices_and_all_starts(self):
        self.assertEqual((order.WIDTH, order.STRIPES, order.TOTAL),
                         (codec.N, codec.STRIPES, codec.TOTAL))
        expected = [stripe*codec.N+col for base in range(0, codec.STRIPES, 6)
                    for col in range(codec.N) for stripe in range(base, base+6)]
        self.assertEqual([order.ordinal(t) for t in range(codec.TOTAL)], expected)
        self.assertEqual([order.position(i) for i in expected], list(range(codec.TOTAL)))
        self.assertEqual([order.position(i) for i in (1978, 1979)], [1973, 1979])
        for k in range(1, 7):
            self.assertEqual(order.failures(k), dict(windows=1981-k, unrecoverable=0))
            self.assertEqual(order.failures(k, cross_frame=True),
                             dict(windows=1980, unrecoverable=0))
        self.assertEqual(order.failures(2, interleaved=False)["unrecoverable"], 1920)
        # Seven can straddle a tile boundary without repeating a stripe.
        self.assertEqual(order.failures(7), dict(windows=1974, unrecoverable=1920))
        for i in (-1, codec.TOTAL):
            with self.assertRaisesRegex(ValueError, "outside_frame"):
                order.ordinal(i)

    def test_mixed_bound_all_credit_states(self):
        # Include cases where another packet type takes time without
        # earning a credit. Resetting credits cannot increase this maximum.
        states = {(c, phase, 0) for c in range(3) for phase in range(9)}
        for n in range(1, 31):
            following = set(states)
            for credit, phase, used in states:
                following.add((min(2, credit+(phase == 8)), (phase+1)%9, used))
                if credit:
                    following.add((credit-1, phase, used+1))
            states = following
            self.assertEqual(max(k for _, _, k in states), order.mixed_bound(n)["wire_window_ohx1_max"])
        self.assertEqual(order.mixed_bound(30), dict(wire_window_ohx1_max=5,
                                                    live_window_ohx1_max=6))


class Receiver(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.canonical = tuple(original())
        cls.stream = tuple(order.transmit(cls.canonical))

    def complete(self, erased, expected):
        slot, ready, count = replay(self.stream, erased)
        self.assertEqual(count, expected)
        self.assertEqual(slot.left, 0)
        self.assertEqual(slot.tail, tail(self.canonical[-1]))
        result = memoryview(slot.data)
        for i, packet in enumerate(self.canonical):
            off = i*codec.BODY
            if result[off:off+codec.BODY] != memoryview(packet)[codec.PREFIX:-4]:
                self.fail(f"codeword mismatch at {i}")
        return slot, ready

    def incomplete(self, stream, erased, *, no_tail=False):
        slot, ready, count = replay(stream, erased)
        self.assertIsNone(ready)
        self.assertIsNone(count)
        self.assertIsNone(slot.job)
        self.assertGreater(slot.left, 0)
        self.assertEqual(slot.tail is None, no_tail)
        with self.assertRaisesRegex(ValueError, "multiple_losses"):
            codec.repair(slot.data, slot.seen)

    def test_same_datagrams_and_crcs(self):
        self.assertEqual(len(self.stream), codec.TOTAL)
        for t, packet in enumerate(self.stream):
            i = order.ordinal(t)
            self.assertIs(packet, self.canonical[i])
            self.assertEqual(w.HEAD.unpack_from(packet)[2], i)
            self.assertEqual(crc32(packet[:-4]), w.CRC.unpack_from(packet, w.LENGTH-4)[0])
        self.assertEqual(tail(self.stream[1973]), tail(self.stream[1979]))
        with self.assertRaisesRegex(ValueError, "short_tile"):
            tuple(order.transmit(self.canonical[:-1]))
        with self.assertRaisesRegex(ValueError, "wrong_frame_or_order"):
            tuple(order.transmit(self.stream))

    def test_two_six_and_seven(self):
        self.incomplete(self.canonical, range(2))
        self.complete(range(2), 2)
        self.complete(range(6), 6)
        self.complete(range(195, 201), 3)  # three parity and three data
        self.incomplete(self.stream, range(7))

    def test_either_certificate_survives_six_but_not_both(self):
        _, ready = self.complete(range(1973, 1979), 1)
        self.assertEqual(ready, 1979)
        _, ready = self.complete(range(1974, 1980), 0)
        self.assertEqual(ready, 1973)
        self.incomplete(self.canonical, {1978, 1979}, no_tail=True)
        self.incomplete(self.stream, {1973, 1979}, no_tail=True)
        self.incomplete(self.stream, range(1973, 1980), no_tail=True)

    def test_late_conflicts_still_rejected(self):
        slot, ready = self.complete((), 0)
        self.assertEqual(ready, 1973)
        last = self.stream[-1]
        body = last[codec.PREFIX:-4]
        self.assertFalse(slot.add(1979, body, slot.tail, 1980))
        with self.assertRaisesRegex(ValueError, "conflicting_terminal"):
            slot.add(1979, body, (slot.tail[0]^1, *slot.tail[1:]), 1981)
        with self.assertRaisesRegex(ValueError, "conflicting_data"):
            slot.add(1979, bytes([body[0]^1])+body[1:], slot.tail, 1982)


if __name__ == "__main__":
    main()
