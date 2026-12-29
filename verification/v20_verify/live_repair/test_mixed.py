"""Small mixed-wire probes. Run mixed.py --full separately for the full Join."""
import unittest

from mixed import (HISTORY, PERIODS, PROFILE, QUOTA, TOTAL, Images, carrier,
                   codec, damage, native, order, room, run, schedule, sweep, w)


class Arbitration(unittest.TestCase):
    def test_credit_bound_and_all_30_packet_starts(self):
        self.assertEqual((PERIODS, HISTORY), (83, 15840))
        for initial in (0, 2):
            self.assertEqual(sweep(initial), dict(initial=initial, windows=171361, maximum_ohx1=5))
            for k in (-1, 0, 1, 82, 83):
                credit = initial
                original = extra = 0
                wire = carrier(k, initial)
                self.assertEqual(wire[-30:], tuple(range(w.LIVE, TOTAL)))
                for index in wire[:-30]:
                    if index < 0:
                        self.assertGreater(credit, 0)
                        self.assertEqual(~index, extra)
                        extra += 1
                        credit -= 1
                    else:
                        self.assertEqual(index, original)
                        original += 1
                        if original % 9 == 0:
                            credit = min(2, credit+1)
                self.assertEqual(original, 1800)
                self.assertEqual(extra, min(192, max(0, HISTORY-k*192)) if k >= 0 else 0)
        self.assertEqual(schedule(2, 2)[:2], (~0, ~1))
        self.assertEqual(schedule(2, 0).index(~0), 9)
        for quota, credit in ((193, 0), (-1, 2), (192, 3)):
            with self.assertRaisesRegex(ValueError, "quota"):
                schedule(quota, credit)
        with self.assertRaisesRegex(ValueError, "unearned_history"):
            schedule(3, 0, w.LIVE)

    def test_actual_wire_boundaries_and_dual_certificates(self):
        def dropped(k):
            row = carrier(k, 2)
            lost, _, _ = damage("mixed", k, row)
            return [row[i] for i in lost]

        self.assertEqual(sum(i < 0 for i in dropped(0)), 5)
        self.assertEqual(dropped(1), list(range(1785, 1815)))
        self.assertEqual(len(dropped(2)+dropped(3)), 30)
        self.assertEqual(dropped(2)[-1], TOTAL-1)
        self.assertEqual(dropped(3)[:2], [~0, ~1])
        self.assertEqual(dropped(8), list(range(1799, 1829)))
        for k, wanted in ((10, (0, 1979)), (20, (1, 1978))):
            holes = []
            for index in dropped(k):
                if index < 0:
                    image, pos = divmod(k*QUOTA+(~index), codec.TOTAL)
                    holes.append((image, order.ordinal(pos)))
            self.assertIn(wanted, holes)
            self.assertNotIn((wanted[0], wanted[1] ^ 1), holes)
            if k == 10:
                self.assertIn((1, 0), holes)

    def test_legacy_live_decoder_does_not_consume_olx1(self):
        room()
        src = Images(0)
        src.prepare(1)
        old = native.Decoder(PROFILE)
        for i in (0, w.LIVE):
            self.assertIsNone(old.push(src.tx.packets[i].tobytes(), PROFILE.peer))
        self.assertEqual(old.counts["header"], 1)
        self.assertEqual(old.counts["aborted"], 1)


class Integration(unittest.TestCase):
    def test_restored_bytes_do_not_authorize_partial_history(self):
        r = run()
        self.assertEqual(r["error"], "incomplete")
        self.assertEqual((r["exact_slots"], r["private_images_checked"]), (1, 1))
        self.assertEqual(r["released_images_checked"], 0)
        self.assertIsNone(r["join"])
        self.assertGreater(r["mixed_batches"], 0)
        self.assertEqual(sum(r["losses"].values()), 6*30+2+2)
        self.assertEqual(r["history_fec"]["erasure"], 2)
        self.assertGreaterEqual(r["history_fec"]["recovered"], 7)
        self.assertEqual(r["decoder"]["repaired_packets"], r["losses"]["original"])
        self.assertEqual(r["decoder"]["repaired_frames"], 7)
        self.assertGreater(r["decoder"]["fast_packets"], r["live"]*1700)

    def test_two_damaged_words_one_history_stripe(self):
        r = run("same_history", initial=0)
        self.assertEqual(r["history_fec"]["erasure"], 2)
        self.assertEqual((r["error"], r["exact_slots"]), ("incomplete", 0))
        self.assertEqual(r["released_images_checked"], 0)

    def test_unrecoverable_live_is_never_stitched(self):
        for case in ("long", "same_live", "live_crc"):
            with self.subTest(case=case):
                r = run(case)
                self.assertEqual(r["error"], "discontinuous_live")
                self.assertEqual(r["decoder"]["aborted"], 1)
                self.assertEqual(r["released_images_checked"], 0)
                if case == "live_crc":
                    self.assertEqual(r["decoder"]["packet_crc"], 2)

    def test_resealed_out_of_range_id_and_wrong_history_body(self):
        for case, message in (("header", "header"), ("poison", "inconsistent_parity")):
            with self.subTest(case=case):
                r = run(case)
                self.assertEqual(r["error"], message)
                self.assertEqual(r["released_images_checked"], 0)


if __name__ == "__main__":
    unittest.main()
