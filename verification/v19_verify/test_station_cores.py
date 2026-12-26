"""Only simulated process masks and synthetic PDH rows. No live queries."""
import ctypes as ct
import json
import unittest
from unittest.mock import Mock, patch

if __package__:
    from . import core_load, station_cores as cores
else:
    import core_load
    import station_cores as cores


class Simulated:
    def __init__(self, allowed=0xffff, system=0xffff):
        self.mask, self.system = allowed, system
        self.writes = []
        self.fail = self.ignore = None

    def read(self):
        return self.mask, self.system

    def write(self, mask):
        self.writes.append(mask)
        if mask == self.fail:
            raise OSError("simulated write failure")
        if mask != self.ignore:
            self.mask = mask


class Selection(unittest.TestCase):
    def test_default_and_malformed_no_api(self):
        with patch.object(cores, "_Current", side_effect=AssertionError):
            with cores.scope() as record:
                self.assertIsNone(record)
            for bad in (0, True, (), "", " ", "1, 2", "4-", "1,1", "1-3,3",
                        "3-1", "3-3", "-2", "+1", "07", "1.2", "1:3", "1,,2",
                        ",2", "1,", "64", "0-64", "2-999", "０", "3\n", "1"*300):
                with self.subTest(spec=bad), self.assertRaises(ValueError), cores.scope(bad):
                    self.fail("bad selector reached body")

    def test_only_current_process_and_group(self):
        api = Mock()
        api.GetActiveProcessorGroupCount.return_value = 2
        with patch.object(ct, "WinDLL", create=True, return_value=api), \
                patch.object(cores.os, "name", "nt"):
            with self.assertRaisesRegex(RuntimeError, "single_group"), cores.scope("1"):
                self.fail("two processor groups")
            api.GetProcessAffinityMask.assert_not_called()
            api.SetProcessAffinityMask.assert_not_called()
            api.GetActiveProcessorGroupCount.return_value = 1
            state = Simulated()

            def read(process, before, system):
                self.assertEqual(process.value, ct.c_void_p(-1).value)
                before._obj.value, system._obj.value = state.read()
                return 1

            def write(process, mask):
                self.assertEqual(process.value, ct.c_void_p(-1).value)
                state.write(mask)
                return 1

            api.GetProcessAffinityMask.side_effect = read
            api.SetProcessAffinityMask.side_effect = write
            with cores.scope("1-7") as record:
                self.assertEqual(state.mask, 0xfe)
                self.assertEqual(record["effective"], list(range(1, 8)))
                self.assertIsNone(record["restored"])
            self.assertEqual(state.writes, [0xfe, 0xffff])
            self.assertTrue(json.loads(json.dumps(record))["restored"])
            self.assertFalse(record["children_verified"])

    def test_partial_allow_list_and_overlap(self):
        state = Simulated(allowed=0xae)
        with patch.object(cores, "_Current", return_value=state):
            for denied in ("0", "2-4", "1-3,7,15"):
                with self.assertRaisesRegex(ValueError, "not_allowed"), cores.scope(denied):
                    self.fail("mask expanded beyond caller")
            with cores.scope("1-3,5,7") as unchanged:
                self.assertFalse(unchanged["changed"])
                self.assertEqual(state.writes, [])
            self.assertTrue(unchanged["restored"])
            with cores.scope("7,1-3") as live:
                with self.assertRaisesRegex(RuntimeError, "scope_busy"), cores.scope("1"):
                    self.fail("overlapping process-wide context")
                self.assertEqual(live["effective"], [1, 2, 3, 7])
            self.assertEqual(state.writes, [0x8e, 0xae])

    def test_no_truncation_and_bad_initial_mask(self):
        for mask, system in [(0, 0xffff), (3, 5), (3, 1 << 64)]:
            state = Simulated(mask, system)
            with patch.object(cores, "_Current", return_value=state), \
                    self.assertRaisesRegex(RuntimeError, "bad_mask"), cores.scope("0"):
                self.fail("invalid allowed mask")
            self.assertFalse(state.writes)
        state = Simulated((1 << 64)-1, (1 << 64)-1)
        with patch.object(cores, "_Current", return_value=state), cores.scope("63") as record:
            self.assertEqual(record["effective"], [63])
            self.assertEqual(state.mask, 1 << 63)
        self.assertEqual(record["previous"], list(range(64)))

    def test_interruption_restores_and_can_reenter(self):
        state = Simulated()
        with patch.object(cores, "_Current", return_value=state):
            with self.assertRaises(KeyboardInterrupt), cores.scope("1-7") as report:
                self.assertEqual(state.mask, 0xfe)
                raise KeyboardInterrupt()
            self.assertTrue(report["restored"])
            self.assertEqual(state.mask, 0xffff)
            with cores.scope("0") as another:
                self.assertEqual(state.mask, 1)
            self.assertTrue(another["restored"])

    def test_failed_apply_or_readback_never_enters_body(self):
        state = Simulated()
        with patch.object(cores, "_Current", return_value=state):
            state.fail = 0xfe
            with self.assertRaises(OSError), cores.scope("1-7"):
                self.fail("failed setter")
            self.assertEqual(state.writes, [0xfe])
            state.fail, state.ignore = None, 0xfe
            with self.assertRaisesRegex(RuntimeError, "readback"), cores.scope("1-7"):
                self.fail("failed verification")
            self.assertEqual(state.mask, 0xffff)
            self.assertEqual(state.writes[-1], 0xffff)

    def test_restore_failure_is_explicit(self):
        for mode in ("ignore", "fail"):
            state = Simulated()
            setattr(state, mode, state.mask)
            with patch.object(cores, "_Current", return_value=state), \
                    self.assertRaisesRegex(RuntimeError, "restore_"), cores.scope("1-3") as record:
                self.assertEqual(state.mask, 14)
            self.assertFalse(record["restored"])


def synthetic(seconds=12):
    # Group zero, one interrupt-heavy CPU, two lightly loaded, one busy.
    raw = {"0,0": [1_900_000, 450_000, 20_000], "0,1": [1_800_000, 1_000, 500],
           "0,2": [1_750_000, 1_500, 100], "0,3": [30_000, 3_000, 100]}
    rows = [dict(begin=i/4, end=(i+1)/4, ticks=2_500_000, valid=True, reason="", raw=raw)
            for i in range(seconds*4)]
    return dict(rows=rows, status="ok", schema=core_load.SCHEMA, period_s=core_load.PERIOD)


class Advice(unittest.TestCase):
    def test_suggestion_uses_only_given_counters(self):
        source = synthetic()
        before = json.dumps(source)
        with patch.object(cores, "_Current", side_effect=AssertionError), \
                patch.object(core_load, "Watch", side_effect=AssertionError):
            result = cores.recommend(source, 0., 12., allowed="0-3", count=2)
        self.assertEqual(json.dumps(source), before)
        self.assertEqual(result["candidate"], "1,2")
        self.assertFalse(result["applied"])
        self.assertEqual(result["valid"], 47)
        self.assertGreater(result["coverage_pct"], 95.)

    def test_no_guess_on_sparse_ambiguous_or_incomplete_records(self):
        for span, allowed, count, reason in [(6., "0-3", 2, "coverage"),
                                              (18., "0-3", 2, "coverage"),
                                              (12., "1-4", 2, "missing_processors"),
                                              (12., "1-2", 2, "width")]:
            with self.assertRaisesRegex(ValueError, reason):
                cores.recommend(synthetic(), 0., span, allowed=allowed, count=count)
        source = synthetic()
        raw = source["rows"][0]["raw"]
        raw["0,2"] = raw["0,1"]
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            cores.recommend(source, 0., 12., allowed="0-3", count=1)
        raw["1,0"] = raw["0,0"]
        with self.assertRaisesRegex(ValueError, "single_group"):
            cores.recommend(source, 0., 12., allowed="0-3", count=2)


if __name__ == "__main__":
    unittest.main()
