"""Reference, accelerated and cross-language tests. No physical I/O."""
from itertools import chain
import unittest
import numpy as np

from fixture import TEST, TICKS, pack, packets, pattern, crc, batches, w, ROOT
from geometry_v11.v20 import wire_native as fast


def edited(packet, offset):
    payload = bytearray(packet[:-4])
    payload[offset] ^= 1
    return crc(payload)


def decode(d, stream, start=1., spacing=1.2e-5):
    if isinstance(d, fast.Decoder):
        return [f for buf, n in batches(stream, start, spacing) for f in d.batch(buf, n)]
    return [f for k, p in enumerate(stream) if
            (f := d.push(p, TEST.peer, start + spacing*k)) is not None]


class Wire(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fast.build()
        cls.pat = pattern()
        cls.small = pack(cls.pat, False)
        cls.large = pack(cls.pat, True)
        cls.live = list(packets(cls.small))
        cls.still = list(packets(cls.large))

    def each(self, spec=TEST):
        yield w.Decoder(spec)
        yield fast.Decoder(spec)

    def check_frame(self, frame, full):
        self.assertEqual(frame.full, full)
        self.assertEqual(frame.seq, 1)
        self.assertEqual(frame.confidence_mask, 255 if full else 0x92)
        self.assertEqual(frame.tick, TICKS)
        ok = (self.pat["disp_q"] > 0) & (self.pat["disp_q"] < 6144) & ((self.pat["conf"] & 18) == 2)
        y = self.pat["left"]
        xy = y if full else (y >> 4) * 17
        for got, expected in [(frame.q, self.pat["disp_q"]), (frame.trusted, ok),
                              (frame.conf, self.pat["conf"] & frame.confidence_mask), (frame.preview, xy)]:
            self.assertFalse(got.flags.writeable)
            self.assertTrue(np.array_equal(got, expected))
        if full:
            self.assertFalse(frame.pixels.flags.writeable)
            self.assertEqual(frame.pixels.tobytes(), self.pat.tobytes())
        else:
            self.assertIsNone(frame.pixels)

    def test_legal(self):
        for full, stream in ((True, self.still), (False, self.live)):
            for d in self.each():
                x, = decode(d, stream)
                self.check_frame(x, full)
                if isinstance(d, fast.Decoder):
                    self.assertEqual(d.counts["fast_packets"], len(stream)-2)

    def test_reorder_duplicate_and_conflict(self):
        p = self.live
        for d in self.each():
            x, = decode(d, [p[-1], p[-1], p[1], p[0], *p[2:-1]])
            self.check_frame(x, False)
            self.assertEqual(d.counts["duplicate"], 1)
        for d in self.each():
            self.assertFalse(decode(d, chain(p[:300], [edited(p[290], 300)], p[300:])))
            self.assertEqual(d.counts["conflict"], 1)

    def test_holes_late_and_recovery(self):
        for d in self.each():
            a, = decode(d, self.live)
            hole = list(packets(self.small, 2))
            self.assertFalse(decode(d, hole[1:], 2.))
            again, = decode(d, chain(packets(self.small, 3), [hole[0]]), 2.024)
            self.assertFalse(again.follows(a))
            b, = decode(d, packets(self.small, 4), 4.)
            self.assertTrue(b.follows(again, period=(TICKS, TICKS)))
            self.assertEqual(d.counts["late"], 1)
            self.assertEqual(d.counts["incomplete"], 1)
            self.assertFalse(decode(d, packets(self.small, 5, tick=3*TICKS), 5.))
            self.assertEqual(d.counts["stale_exposure"], 1)

    def test_wrap_timeout(self):
        for d in self.each():
            a, = decode(d, packets(self.small, w.MASK32, tick=w.MASK64+1-TICKS))
            b, = decode(d, packets(self.small, 0, tick=0), 2.)
            self.assertTrue(b.follows(a, period=(TICKS, TICKS)))
            self.assertFalse(decode(d, self.live, 3., .00012))
            self.assertEqual(d.counts["timeout"], 1)

    def test_packet_errors_with_and_without_valid_crc(self):
        for index, offset, reason in ((1, 16, "header"), (500, 32, "header"),
                (5, 28, "phase_or_stamp"), (888, 44, "header"), (70, 45, "header"),
                (3, 41, "phase_or_stamp"), (1, 51, "certificate"), (798, 341, "frame_crc"),
                (-1, 50, "frame_crc"), (-1, 55, "point_count"), (42, None, "packet_crc")):
            msgs = self.live.copy()
            p = msgs[index]
            msgs[index] = edited(p, offset) if offset else p[:-1]+bytes([p[-1]^1])
            for d in self.each():
                self.assertFalse(decode(d, msgs))
                self.assertEqual(d.counts[reason], 1, (index, reason, d.counts))
        for full in (True, False):
            x = self.pat.copy()
            x["disp_q"][520, 900] = 7011
            msgs = list(packets(pack(x, full)))
            for d in self.each():
                self.assertFalse(decode(d, msgs))
                self.assertEqual(d.counts["illegal_code"], 1)

    def test_wrong_source(self):
        for d in self.each():
            for p in self.live[:10]:
                d.push(p, ("192.0.2.99", 52010), .5)
            self.assertIsNone(d.high)
            self.assertEqual(d.counts["foreign"], 10)

    def test_calibration_only(self):
        spec = w.RawProfile(0, 20, 0x11223344, False, TEST.peer)
        x = self.pat.copy()
        x["left"] = x["right"] = x["conf"] = 0
        x["disp_q"] = 65535
        msgs = list(packets(pack(x, True), profile=spec))
        for d in self.each(spec):
            r, = decode(d, msgs)
            self.assertIsInstance(r, w.RawPair)
            self.assertFalse(hasattr(r, "q"))
            self.assertTrue(np.array_equal(r.raw_right, self.pat["raw_right"]))
        for d in self.each():
            self.assertFalse(decode(d, msgs))
        for name, value in (("left", 1), ("right", 1), ("disp_q", 0), ("conf", 2)):
            bad = x.copy()
            bad[name][20, 700] = value
            d = fast.Decoder(spec)
            self.assertFalse(decode(d, packets(pack(bad, True), profile=spec)))
            self.assertEqual(d.counts["raw_only_fields"], 1)

    def test_rtl_packets(self):
        base = ROOT / ".sim_out/v20/stream"
        if not (base / "live.udp").is_file():
            self.skipTest("run the stream RTL test first")
        for name, seq, n in (("live", 10, 1800), ("still", 20, 5040)):
            data = (base / (name+".udp")).read_bytes()
            self.assertEqual(len(data), w.LENGTH*n)
            msgs = [data[i:i+w.LENGTH] for i in range(0, len(data), w.LENGTH)]
            x, = decode(w.Decoder(TEST), msgs)
            y, = decode(fast.Decoder(TEST), msgs)
            self.assertEqual(x.seq, seq)
            self.assertEqual(x.full, n == 5040)
            for key in ("q", "trusted", "conf", "preview", "pixels"):
                self.assertTrue(np.array_equal(getattr(x, key), getattr(y, key)))
            print("RTL", name, hex(x.crc), x.invalid, x.excluded)


if __name__ == "__main__":
    unittest.main(verbosity=2)
