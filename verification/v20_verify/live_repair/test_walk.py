"""Short synthetic checks for the packetized walk. No session or sockets."""
from itertools import islice
from time import perf_counter
import unittest
from zlib import crc32

from packet_walk import (BODY, EDGES, PERIOD, PROFILE, SEED, SHORT, TOTAL,
                         Ledger, PacketCamera, Sender, losses, repair, room, short, w)


class PacketWalk(unittest.TestCase):
    def test_deterministic_single_window(self):
        bursts = list(islice(losses(SEED), 576))
        self.assertEqual(bursts, list(islice(losses(SEED), 576)))
        self.assertEqual(bursts[:4], [(0, 30), (885, 30), (1770, 30), (1799, 30)])
        self.assertEqual(sorted(n for _, n in bursts[len(EDGES):SHORT]), list(range(1, 31)))
        for start, width in bursts:
            self.assertTrue(0 <= start < w.LIVE and 1 <= width <= 30)
            missing = range(start, min(start+width, w.LIVE))
            needed = {w.LIVE + i%30 for i in missing}
            self.assertEqual(len(needed), len(missing))
            self.assertTrue(needed.isdisjoint(range(start, start+width)))

    def test_whole_source_and_missing_last_repair(self):
        room()
        camera = PacketCamera(SEED, Ledger())
        crc, invalid, excluded, _ = camera.payload((camera.left.angles[0], 0), False)
        proof = crc, invalid, excluded
        tx = camera.sender
        self.assertIsInstance(tx, Sender)
        terminal = tx.originals(1, camera.packed, proof)
        tx.trailer(camera.packed, terminal)
        self.assertEqual(len(tx.packets), 1830)
        source = memoryview(camera.packed).cast("B")
        for i, row in enumerate(tx.packets):
            self.assertEqual(len(row), w.LENGTH)
            self.assertEqual(crc32(row[:BODY]), w.CRC.unpack_from(row, BODY)[0])
            header = w.HEAD.unpack_from(row)
            base = i < w.LIVE
            self.assertEqual(header[:4], (b"OSH4", 1, i, 1800) if base else
                             (b"OLX1", 1, i-1800, 30))
            self.assertEqual(header[4:13], (1280, 720, PROFILE.calib_id, PROFILE.cfg_epoch,
                                            round(PERIOD), PROFILE.session_id, 0, 865, 865))
            self.assertEqual(header[13:17], (int(i == 1799) if base else 8, 6, 20, 1))
            self.assertEqual(header[17:], (*proof, 550123) if i >= 1799 else (0,)*4)
            if base:
                self.assertEqual(row[w.HEAD.size:BODY].tobytes(),
                                 source[i*w.PAYLOAD:(i+1)*w.PAYLOAD])
        # No source fallback. After 1799..1828 are erased, the only
        # remaining repair datagram is needed to reconstruct the terminal.
        tx.packets[-1, -1] ^= 1
        with self.assertRaisesRegex(ValueError, "native_delivery"):
            tx.transmit(camera.decoder, 1799, 30)
        self.assertEqual(camera.decoder.counts["repair_crc"], 1)
        self.assertEqual(camera.decoder.counts["live"], 0)
        self.assertIsNone(camera.decoder.verified)
        self.assertIsNone(camera.decoder.last_delivery)
        room()

    def test_real_batch_clock_and_receipts(self):
        room()
        ledger = Ledger()
        cam = PacketCamera(SEED, ledger)
        for seq, (start, width) in enumerate(EDGES, 1):
            before = perf_counter()
            frame, _ = cam.capture(seq, (cam.left.angles[0], 0), False)
            after = perf_counter()
            s = ledger.samples[-1]
            holes = tuple(range(start, min(w.LIVE, start+width)))
            self.assertEqual(s.receipt, repair.Receipt(seq, round(seq*PERIOD), frame.crc, 0, holes))
            self.assertTrue(before <= frame.first_s <= frame.complete_s <= s.returned_s <= after)
            self.assertTrue(0 < s.batch_s <= s.dispatch_s <= sum(cam.timings[-1]))
            self.assertTrue((cam.sender.packets[start:start+width] == 0).all())
            self.assertIsNone(cam.decoder.verified)
            del frame
        report = ledger.report(4)
        self.assertEqual(report["lost_original"], 91)
        self.assertEqual(report["lost_parity"], 29)
        self.assertEqual(report["received"], 4 * (TOTAL-30))
        with self.assertRaisesRegex(ValueError, "ledger_counts"):
            ledger.report(5)
        room()

    def test_bad_counts_still_vetoed_after_recovery(self):
        room()
        cam = PacketCamera(SEED, Ledger())
        crc, invalid, excluded, _ = cam.payload((cam.left.angles[1], 0), False)
        with self.assertRaisesRegex(ValueError, "native_delivery"):
            cam.decode(1, 0, (crc, invalid, excluded+1))
        self.assertEqual(cam.decoder.counts["point_count"], 1)
        self.assertEqual(cam.decoder.counts["repaired_frames"], 0)
        self.assertFalse(cam.ledger.samples)
        self.assertIsNone(cam.decoder.last_delivery)
        room()

    def test_short_plane_oracle(self):
        report = short()
        self.assertEqual(report["independent_plane_checks"], SHORT)
        self.assertFalse(report["paced"])
        packets = report["packets"]
        self.assertEqual(packets["decoder"]["repaired_frames"], SHORT)
        self.assertEqual(packets["exact_packed_bytes"], SHORT * 2304000)
        self.assertEqual(packets["exact_tail_bytes"], SHORT * 16)
        self.assertGreater(packets["minimum_fast_packets"], 1700)
        self.assertEqual(packets["generated"] - packets["received"], 4*30 + sum(range(1, 31)))
        self.assertEqual(set(packets["burst_histogram"]), set(range(1, 31)))
        self.assertFalse(packets["socket"] or packets["wire_pacing"] or packets["history_packets"])


if __name__ == "__main__":
    unittest.main()
