"""Recovery byte identity and receiver vetoes using synthetic inputs only."""
from itertools import chain
import unittest

from compare_vectors import (COLUMNS, ROWS, SEED, ZERO, _recover, _spans, erase,
                             np, original, sample, w)
from fixture import TEST, crc, feed, pack, packets, pattern
from geometry_v11.v20.live_repair import Decoder, redundancy


class Kernels(unittest.TestCase):
    def test_grouping(self):
        self.assertEqual(list(_spans([])), [])
        self.assertEqual(list(_spans([29])), [(29, 30)])
        self.assertEqual(list(_spans([28, 29, 0, 1, 2])), [(0, 3), (28, 30)])
        self.assertEqual(list(_spans([21, 5, 22, 7, 6, 17])), [(5, 8), (17, 18), (21, 23)])
        for start in range(COLUMNS):
            for width in range(1, COLUMNS+1):
                groups = {(start+i) % COLUMNS for i in range(width)}
                ranges = list(_spans(groups))
                self.assertLessEqual(len(ranges), 2)
                self.assertEqual([g for a, b in ranges for g in range(a, b)], sorted(groups))

    def test_byte_identity_all_widths_and_scattered_rows(self):
        rng = np.random.default_rng(SEED)
        source, blocks = sample(rng)
        data = bytearray(source)
        sets = [(0,), (1799,), tuple(range(27, 38)), tuple(range(1770, 1800)),
                (0, 31, 92, 289, 1775, 1799)]
        for width in range(1, COLUMNS+1):
            first = int(rng.integers(w.LIVE-width+1))
            sets.append(tuple(range(first, first+width)))
            sets.append(tuple(int(rng.integers(ROWS))*COLUMNS + int(col)
                              for col in rng.permutation(COLUMNS)[:width]))
        for holes in sets:
            self.assertEqual(len(holes), len({p % COLUMNS for p in holes}))
            for method in (original, _recover):
                erase(data, holes)
                method(data, blocks, holes)
                self.assertTrue(data == source, (method.__name__, holes))


class Audited(Decoder):
    verified = None

    def _restore(self, *args):
        arrays = super()._restore(*args)
        self.verified = self.data
        return arrays


class Receiver(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.batch = pack(pattern(SEED), False)
        cls.stream = tuple(packets(cls.batch, 11))
        cls.extra = tuple(redundancy(cls.batch[0], cls.stream[-1]))

    def check_frame(self, decoder, frame, holes):
        self.assertTrue(decoder.verified == self.batch[0])
        self.assertEqual((frame.crc, frame.invalid, frame.excluded, frame.commit_ticks), self.batch[1])
        self.assertEqual(decoder.last_delivery.recovered, tuple(sorted(holes)))
        self.assertEqual(decoder.counts["repaired_packets"], len(holes))
        self.assertEqual(decoder.counts["live"], 1)
        self.assertFalse(frame.q.flags.writeable)

    def test_single_run_wrap_and_missing_terminal(self):
        for start, width in ((4, 11), (26, 13), (1770, 30), (1797, 30)):
            d = Audited(TEST)
            stream = self.stream+self.extra
            f, = feed(d, chain(stream[:start], stream[start+width:]))
            self.check_frame(d, f, range(start, min(start+width, w.LIVE)))

    def test_unordered_parity_and_last_data_make_holes_unique(self):
        holes = {1, 33, 64, 158, 1702, 1799}
        delayed = 31  # Shares column 1 until this actual original arrives.
        d = Audited(TEST)
        data = (self.stream[i] for i in reversed(range(w.LIVE))
                if i not in holes and i != delayed)
        self.assertFalse(feed(d, chain(data, reversed(self.extra))))
        self.assertIsNone(d.last_delivery)
        for i in holes | {delayed}:
            self.assertEqual(d.data[i*w.PAYLOAD:(i+1)*w.PAYLOAD], ZERO)
        f = d.push(self.stream[delayed], TEST.peer, 1.035)
        self.assertEqual(f.complete_s, 1.035)
        self.check_frame(d, f, holes)
        self.assertFalse(feed(d, (self.stream[i] for i in holes), start=1.04))
        self.assertEqual(d.counts["live"], 1)

    def test_double_loss_and_absent_column_stay_unpublished(self):
        for holes, blocked in (({2, 32}, set()), ({2, 8}, {8}), (set(range(31)), set())):
            d = Audited(TEST)
            data = (p for i, p in enumerate(self.stream) if i not in holes)
            parity = (p for i, p in enumerate(self.extra) if i not in blocked)
            self.assertFalse(feed(d, chain(data, parity)))
            self.assertEqual(d.left, len(holes))
            self.assertIsNone(d.verified)
            self.assertIsNone(d.last_delivery)
            d.expire(1.3)
            self.assertEqual(d.counts["timeout"], 1)
            self.assertIsNone(d.active)

    def test_bad_packet_bad_frame_and_conflicting_tail(self):
        for offset, reseal, why in ((w.HEAD.size+1, False, "repair_crc"),
                                    (w.HEAD.size+1, True, "frame_crc"),
                                    (w.HEAD.size-1, True, "repair_certificate")):
            bad = bytearray(self.extra[2])
            bad[offset] ^= 1
            packet = crc(bad[:-4]) if reseal else bytes(bad)
            d = Audited(TEST)
            self.assertFalse(feed(d, chain(self.stream[:1], self.stream[3:],
                                           (self.extra[1], packet))))
            self.assertEqual(d.counts[why], 1)
            self.assertEqual(d.counts["repaired_frames"], 0)
            self.assertIsNone(d.verified)
            self.assertIsNone(d.last_delivery)
            self.assertIsNone(d.active)
            next_data = tuple(packets(self.batch, 12))
            next_extra = redundancy(self.batch[0], next_data[-1])
            f, = feed(d, chain(next_data[1:], next_extra), start=1.04)
            self.assertEqual((f.seq, f.segment), (12, 1))
            self.check_frame(d, f, (0,))


if __name__ == "__main__":
    unittest.main()
