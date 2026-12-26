"""Pure synthetic V19 continuity tests. No driver, frames, socket or archive."""
import copy
import json
import random
import unittest

from flow_account import account
from reentry_capacity import evaluate, CLOCK, MASK32, MASK64


def sample(rx, no_analysis=(), no_drawing=(), *, base=0, start=0, step=642512, tweak=None):
    def ident(j):
        return (base+j) & MASK32
    def tick(j):
        return (start+j*step+(tweak or {}).get(j, 0)) & MASK64
    pc = [n for n in rx if n not in no_analysis]
    draw = [n for n in pc if n not in no_drawing]
    trace = dict(frequency_hz=CLOCK,
                 rx=[[n*.024, ident(n), tick(n), 5+n, 17., 14.] for n in rx],
                 analysed=[[n*.024+.007, ident(n)] for n in pc])
    view = dict(times=[n*24 for n in draw], ids=list(map(ident, draw)), duration=24*(rx[-1]+1),
                keys=["%08x-%016x-%08x" % (ident(n), tick(n), 5+n) for n in draw])
    stats = account(map(ident, rx), map(ident, pc), view["ids"], map(ident, rx))
    return trace, view, stats


class Capacity(unittest.TestCase):
    def test_warm_prefix_and_crop(self):
        a = evaluate(*sample([0, 1, 3, 4, 5, 6, 12, 18], [1, 4], [0, 12, 18]))
        self.assertEqual((a["runs"], a["first_run"], a["span"]), (1, 4, 4))
        self.assertEqual(a["after_gap"]["runs"], 0)
        self.assertTrue(a["first_run_warm"])
        self.assertFalse(a["measured_model_rate"])
        self.assertEqual(json.loads(json.dumps(a, allow_nan=False)), a)
        for r in a["estimates"]:
            # 3 already live, 4 skipped, 5 first new vote, 6 second.
            self.assertEqual((r["rx"], r["analysed"], r["drawn"]), (4, 2, 2))
            self.assertIsNone(r["first_draw_sensor_ms_p95"])
        one = evaluate(*sample([3]))["estimates"][0]
        self.assertEqual((one["drawn"], one["runs_with_draw"]), (1, 0))

    def test_short_runs_and_right_edge(self):
        rx = [0, *range(2, 9), *range(10, 19), *range(20, 30), *range(31, 40)]
        x = evaluate(*sample(rx))
        self.assertEqual((x["runs"], x["longest"], x["last_run"]), (5, 10, 9))
        self.assertEqual(x["after_gap"], dict(runs=4, accepted=35, analysed=35, drawn=35,
                                               under_8=1, under_10=3, longest=10))
        zero = x["estimates"][0]
        self.assertEqual((zero["drawn"], zero["runs_with_draw"]), (2, 1))
        self.assertEqual(zero["first_draw_sensor_ms_p50"], round(9*642512/27000, 3))
        self.assertEqual([a["after_gap_drawn"] for a in x["estimates"]], [1, 0, 0, 0])

    def test_tick_gate_and_both_wraps(self):
        # 42 Hz: earliest ordinal = 9 + max(1,ceil(cold / period)).
        rx = [0, *range(2, 72)]
        expected = evaluate(*sample(rx))
        for base in (MASK32, MASK32-20):
            report = evaluate(*sample(rx, base=base, start=MASK64-17*642512))
            self.assertEqual(report, expected)
            for row, earliest in zip(report["estimates"], [10, 26, 43, 60], strict=True):
                self.assertEqual(row["after_gap_drawn"], 71-earliest)
                self.assertEqual(row["first_draw_sensor_ms_p95"], round((earliest-1)*642512/27000, 3))

    def test_exact_tick_ready_and_one_tick_late(self):
        # At 30 Hz, exposure 20 of run 2 lands 400 ms after exposure 8.
        rx = [0, *range(2, 23)]
        exact = evaluate(*sample(rx, step=900000))
        early = evaluate(*sample(rx, step=900000, tweak={21: -1}))
        self.assertEqual(exact["estimates"][1]["after_gap_drawn"], 1)
        self.assertEqual(early["estimates"][1]["after_gap_drawn"], 0)

    def test_launch_requires_analysis_and_votes_do_not_require_drawing(self):
        # Run 2 starts at ID 2. Skip #8, launch #9, skip #10, vote on
        # #11 and #12. Draw only #13 and #14 of the three eligible analyses.
        a = evaluate(*sample([0, *range(2, 16)], [9, 11], [13]))
        z = a["estimates"][0]
        self.assertEqual((z["rx"], z["analysed"], z["drawn"]), (6, 4, 3))
        self.assertEqual(z["first_draw_sensor_ms_p50"], round(12*642512/27000, 3))

    def test_analysis_slot_reset(self):
        # A delta of four loses votes only. A delta of five also loses the
        # installed key and must launch again from the current full ring.
        rx = [0, *range(2, 23)]
        # Both include warm ID 0 and IDs 11, 12, 13. The final stretch
        # starts at ID 18 for a short hole and ID 20 for the larger hole.
        for missed, expected in (([14, 15, 16], 9), ([14, 15, 16, 17], 7)):
            a = evaluate(*sample(rx, missed))
            z = a["estimates"][0]
            self.assertEqual(z["analysed"], expected)
            self.assertEqual(z["drawn"], expected)
            self.assertEqual(z["rx"], 13)

    def test_independent_window_oracle(self):
        # Each hypothetical frame asks for an earlier completed seed and two
        # consecutive challenges by set membership, independently of voting.
        rng = random.Random(33143)
        for _ in range(80):
            end = rng.randrange(70, 135)
            rx = [0, *range(2, end+1)]
            omit = {i for i in range(2, end) if rng.random() < .22}
            hidden = {i for i in range(2, end) if rng.random() < .32}
            pc = sorted(set(rx[1:])-omit)
            cuts = [i for i, j in zip(pc[1:], pc) if i-j > 4]
            r = evaluate(*sample(rx, omit, hidden))
            for row in r["estimates"]:
                delta = row["cold_ms"] * 27000
                eligible = [k for k in pc if k-1 in pc and any(
                    j >= 9 and j < k-1 and (k-1-j)*642512 >= delta and
                    not any(j < cut <= k for cut in cuts) for j in pc)]
                self.assertEqual(row["analysed"], 1+len(eligible))
                self.assertEqual(row["after_gap_drawn"], len(set(eligible)-hidden))

    def test_reject_bad_evidence(self):
        source = sample([0, 2, 3, 4, 5], (), [3])
        for change in (
            lambda t,v,f: t.update(frequency_hz=1),
            lambda t,v,f: t["rx"][2].__setitem__(1, 2),
            lambda t,v,f: t["rx"][2].__setitem__(2, 2),
            lambda t,v,f: t["rx"][2].__setitem__(2, t["rx"][1][2]),
            lambda t,v,f: t["rx"][2].__setitem__(2, MASK64+1),
            lambda t,v,f: t["rx"][2].__setitem__(0, float("nan")),
            lambda t,v,f: t["rx"][2].__setitem__(3, -1),
            lambda t,v,f: t["analysed"][2].__setitem__(0, t["rx"][2][0]-.01),
            lambda t,v,f: t["analysed"].reverse(),
            lambda t,v,f: t["analysed"].pop(),
            lambda t,v,f: v["times"].append(0),
            lambda t,v,f: v["times"].__setitem__(0, float("inf")),
            lambda t,v,f: v["times"].reverse(),
            lambda t,v,f: v["keys"].__setitem__(2, "other"),
            lambda t,v,f: v["ids"].__setitem__(0, False),
            lambda t,v,f: v.update(mismatched=1),
            lambda t,v,f: f.update(span=7),
            lambda t,v,f: f.update(accepted=3),
            lambda t,v,f: f.update(missing_before_accept=True),
            lambda t,v,f: f.update(longest_receive_gap=2),
            lambda t,v,f: f.pop("until_frame")):
            args = copy.deepcopy(source)
            change(*args)
            with self.subTest(change=change), self.assertRaises(ValueError):
                evaluate(*args)


if __name__ == "__main__":
    unittest.main()
