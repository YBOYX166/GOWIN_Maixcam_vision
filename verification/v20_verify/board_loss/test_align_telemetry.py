"""Run python -B -S test_align_telemetry.py. Synthetic telemetry only."""
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

if __package__:
    from . import align_telemetry as align
else:
    import align_telemetry as align


def fixture(first=10):
    ids = [(first + i) & align.MASK for i in range(8)]
    commits = ids[:2] + ids[3:]
    pairs = [[fid, -274, 0, 0, align.MASK if i <= 2 else 0, 188, 0]
             for i, fid in enumerate(ids)]
    panel = dict(c1=commits[:], d1=commits[:], unscored_pairs=pairs, counts=dict(unscored=8))
    flow = dict(first=first, last=ids[-1], span=8, accepted=6, analysed=6,
                drawn=4, missing_before_accept=2, skipped_analysis=0, skipped_render=2,
                longest_receive_gap=1, until_frame=ids[2], uart_common=7, uart_all=False,
                uart_unreceived=1)
    nic = dict(intervals=1, intervals_with_discards=1, bytes_received=500,
               packets_received=100, driver_discards=3, receive_errors=0)
    measured = dict(exposure_flow=flow, panel=dict(c1_d1=7, issues=dict(sequence=1)),
                    nic=nic, anchor_uncertainty_ms=1.35)
    trace = dict(ids=[ids[i] for i in (0, 3, 4, 7)], times=[30, 100, 150, 230],
                 before=[[0, 2, 100.001, 98.1]] * 4, after=[[1000, 1002, 101.001, 98.1]] * 4,
                 start=0, duration=1000)
    samples = [[99, 99.01, 0, 0, 0, 0], [100.15, 100.16, 100, 20, 5, 0],
               [100.45, 100.46, 600, 120, 8, 0], [101, 101.1, 600, 120, 11, 0]]
    return measured, panel, trace, samples


class Alignment(unittest.TestCase):
    def test_rollover_and_separate_discard_interval(self):
        out = align.analyse(*fixture(align.MASK - 1))
        self.assertEqual(out["both_absent_lost_plus_one"], [0])
        self.assertEqual(out["rx_missing_certain"], [0])
        self.assertEqual(out["rx_missing_ambiguous"], [3, 4])
        self.assertEqual(out["ambiguous_rx_missing_count"], 1)
        self.assertEqual(out["accepted_not_drawn_certain"], [align.MASK])
        self.assertEqual(out["discard_brackets_ms_count"], [[150., 460., 3]])
        self.assertEqual(out["draw_brackets_ids_ms"][0], [align.MASK-1, 1, 30., 100.])

    def test_sequence_scope_independent_of_draw_window(self):
        m, p, t, w = fixture()
        for stream in ("c1", "d1"):
            p[stream].insert(2, 12)
        p["c1"][:0] = [9, 9]
        m["panel"]["c1_d1"] = 8
        m["exposure_flow"].update(uart_common=8, uart_all=True, uart_unreceived=2)
        out = align.analyse(m, p, t, w)
        self.assertEqual(out["session_c1_d1_duplicates"], [1, 0])
        self.assertEqual(out["session_sequence"], 1)
        self.assertTrue(out["uart_all"])
        self.assertFalse(out["both_absent_lost_plus_one"])

    def test_one_witness_or_unhealthy_pair_never_corroborates(self):
        for change in (lambda p: p["c1"].insert(2, 12),
                       lambda p: p["unscored_pairs"][2].__setitem__(5, 0),
                       lambda p: p["unscored_pairs"][3].__setitem__(3, 1)):
            m, p, t, w = fixture()
            change(p)
            self.assertEqual(align.analyse(m, p, t, w)["both_absent_lost_plus_one"], [])

    def test_reject_mixed_data_or_inconsistent_evidence(self):
        for change in (
            lambda m, p, t, w: t["times"].__setitem__(1, float("inf")),
            lambda m, p, t, w: p["unscored_pairs"][2].__setitem__(1, "payload"),
            lambda m, p, t, w: p["c1"].__setitem__(1, True),
            lambda m, p, t, w: t["ids"].__setitem__(1, "11"),
            lambda m, p, t, w: t["after"][0].__setitem__(3, 25),
            lambda m, p, t, w: w[1].__setitem__(3, b"raw"),
            lambda m, p, t, w: w[2].__setitem__(4, 1),
            lambda m, p, t, w: m["nic"].update(driver_discards=4),
            lambda m, p, t, w: m["exposure_flow"].update(uart_unreceived=2),
            lambda m, p, t, w: m["exposure_flow"].update(until_frame=10),
        ):
            evidence = fixture()
            change(*evidence)
            with self.assertRaises(ValueError):
                align.analyse(*evidence)

    def test_basename_hash_and_image_guards(self):
        with patch.object(Path, "resolve", autospec=True,
                          side_effect=lambda path, **kw: path) as resolve:
            for name in ("../chain_20260101_000000_000000.json", "frame.raw", "wire_1.json"):
                with self.assertRaises(ValueError):
                    align.report(name, "chain")
            resolve.assert_not_called()
            name = "wire_20260101_000000_000000.json"
            with (patch.object(Path, "is_file", return_value=True),
                  patch.object(Path, "stat", return_value=SimpleNamespace(st_size=111)),
                  patch.object(Path, "read_bytes") as read):
                for flags in ({"image_data": True}, {"image_data": False, "raw": "bytes"},
                              {"image_data": False}):
                    data = json.dumps(dict(browser="", station="", start="", samples=[], **flags)).encode()
                    read.return_value = data
                    digest = sha256(data).hexdigest() if len(flags) != 1 or flags["image_data"] else ""
                    with self.assertRaises(ValueError):
                        align.report(name, "wire", digest)

    def test_refuse_nested_raw_or_non_numeric_input(self):
        align.numeric_report({"images": False, "wire_events": {"capture_gap": 1}})
        for raw in ({"rx_payload": [5, 9]}, {"images": True}, {"capture_gap": [1]},
                    {"samples": [2, "3"]}, {"keys": ["k" * 129]}):
            with self.assertRaises(ValueError):
                align.numeric_report({"views": [{"trace": raw}]})

    def test_all_six_position_histories(self):
        # 0 drawn, 1 accepted only, 2 witnessed RX loss, 3 no witness or RX.
        histories = {}
        for states in product(range(4), repeat=6):
            undrawn = frozenset(i for i, s in enumerate(states) if s)
            no_commit = frozenset(i for i, s in enumerate(states) if s == 3)
            lost = {i for i, s in enumerate(states) if s >= 2}
            run = longest = 0
            end = None
            for i in range(6):
                run = run + 1 if i in lost else 0
                if run > longest:
                    longest, end = run, i
            key = (undrawn, no_commit, len(lost), longest, end)
            histories.setdefault(key, []).append(lost)
        for inputs, alternatives in histories.items():
            self.assertEqual(align.rx_bounds(*inputs),
                             (set.intersection(*alternatives), set.union(*alternatives)), inputs)


if __name__ == "__main__":
    unittest.main()
