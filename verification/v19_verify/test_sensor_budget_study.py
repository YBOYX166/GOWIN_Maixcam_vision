"""Synthetic checks for sensor_budget_study. Does not read build outputs."""
from fractions import Fraction as F
import unittest

import sensor_budget_study as study


class Budget(unittest.TestCase):
    def test_current(self):
        v = study.mode(42)
        self.assertEqual((v["hts"], v["vts"]), (1896, 984))
        self.assertAlmostEqual(v["fps"], 42.022572124455)
        self.assertAlmostEqual(v["line_ticks27"], 1305.91836734694)
        self.assertAlmostEqual(v["shutter_ms"], 23.7)
        self.assertAlmostEqual(v["mains50_codes"], 413.50210970464)
        self.assertAlmostEqual(v["mains60_codes"], 344.58509142053)
        self.assertAlmostEqual(v["wire_mbps"], 534.46996672498)

    def test_vts_alone_not_enough(self):
        for goal, hts, vts, active_max in (
                (44, 1810, 939, 2596), (45, 1770, 918, 2539), (46, 1732, 898, 2484)):
            row = study.mode(goal)
            self.assertEqual((row["hts"], row["max_vts_at_original_hts"]), (hts, vts))
            self.assertLess(vts, 2 * 480)
            self.assertGreaterEqual(row["fps"], goal)
            self.assertLess(78_400_000 / 984 / (hts + 1), goal)
            self.assertEqual(row["tx_ticks_per_packet_active"], active_max)
            self.assertLess(row["line_ticks27"], 1302)
        for invalid in (43, 41, 44.0, None, False):
            with self.assertRaises(ValueError):
                study.mode(invalid)

    def test_pacing_limit_is_not_a_peak_guarantee(self):
        self.assertEqual(study.mode(44)["active_excess_packets"], 0)
        self.assertAlmostEqual(study.mode(45)["tx_mean_reserve_us"], 89.99412245)
        self.assertGreater(study.mode(45)["active_excess_packets"], 21)
        self.assertLess(study.mode(46)["tx_mean_reserve_us"], -386)
        self.assertGreater(study.mode(46)["active_excess_packets"], 32)

    def test_ordered_edges_and_units(self):
        setup, hold = study.headroom(F("6.455"), F("2.033"))
        self.assertAlmostEqual(setup, -.0774489795918)
        self.assertAlmostEqual(hold, 4.344551020408)
        short, long = study.headroom(F("6.455"), F("2.033"), low=F(45, 100))
        self.assertLess(short, setup)
        self.assertGreater(long, hold)
        self.assertAlmostEqual(short + long, setup + hold)
        for hz, low in ((0, .4), (1, 1), (100, -.2)):
            with self.assertRaises(ValueError):
                study.headroom(0, 0, hz=hz, low=low)

    def setUp(self):
        self.rows = []
        for eye in (1, 2):
            for corner in ("SLOW", "FAST"):
                for i, role in enumerate([f"data[{n}]" for n in range(8)] + ["href", "vsync"]):
                    self.rows.append(f"cam{eye}_pclk cam{eye}_{role}"
                                     f" {i}.1 (r) {corner} {9-i}.01 (r) {corner}")

    def test_report_reduction(self):
        entries = study.pads(self.rows + ["clk_27m cam1_href 0 (r) SLOW 1 (r) SLOW"])
        out = study.limits(entries)
        self.assertEqual((len(entries), len(out)), (40, 12))
        row = out["cam2_data_FAST"]
        self.assertEqual((row["setup_port"], row["hold_port"]), ("cam2_data[7]", "cam2_data[0]"))
        self.assertEqual((row["setup_ns"], row["hold_ns"]), (7.1, 9.01))
        self.assertEqual(out["cam1_vsync_SLOW"]["setup_ns"], 9.1)

    def test_bad_or_ambiguous_table_is_rejected(self):
        first, *rest = self.rows
        for bad in ([], [first, first], [first.replace("(r)", "(f)")],
                    [first.replace("cam1_data", "cam2_data")],
                    [first.replace("SLOW", "FAST", 1)],
                    [first.replace("[0]", "[8]")], [first + " 0.123"]):
            with self.assertRaises(ValueError):
                study.pads(bad + rest)


if __name__ == "__main__":
    unittest.main()
