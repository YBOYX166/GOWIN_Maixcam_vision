"""No simulator, frame sources or networking. Synthetic arithmetic and damaged receipts only."""
import unittest

import speed48_fault as run
import speed48_fault_check as audit
from speed48_fault_driver import CASES, RESET_AT, RESTART, transform


def synthetic(case):
    cid, row = CASES[case]
    gap = int(case == "gap")
    done = 5+max(cid-5, 0)
    _, _, _, first, ids = audit.schedule(case, done)
    e = dict(PAIR=[], LOCK=[], FRAME=[], TAIL=[], MAC=[], BANK=[[0]*8], SCREEN=[[0]*3])
    for i in range(1, ids[-1]+2):
        phys = i+int(gap and i >= 7)
        t = 70061+round((phys-1)*audit.tr.src.FRAME)
        rate = int(i >= 5 and not (gap and 7 <= i < 11))
        e["PAIR"].append([i, phys, i, t, t-104, 104, 1143, 1142, int(i >= 4)])
        e["LOCK"].append([i, rate, rate, 0])
    prefix = owned = 0
    if cid:
        owned = int(row > 0)
        n = audit.N if gap else row*640
        seen = n if gap else max(0, n-8000)
        prefix = 1066 if gap else max(0, seen-2564)//288
        dt = 565038-104 if gap else round(((6+row)*3792+2064)*185625/616000)
        e.update(ABORT=[[cid, n, seen, 0]], CLEAR=[[row, 1+owned, owned, 4*owned]],
                 CANCEL=[[e["PAIR"][cid-1][3]+dt, 1-gap, 1-gap, owned, prefix]])
    else:
        e["RESET"] = [[RESET_AT, RESTART, 1, 1280]]
    lost = 4+int(cid != 0)+4*gap
    flag = 5 if gap else 9 if cid else 1
    for i, seq in enumerate(ids):
        tick = e["PAIR"][seq][3]+2400
        e["FRAME"].append([seq, tick, 0, 0, 0, i+1, lost if seq >= first else 4, flag if seq >= first else 1])
        end = (tick+1600)*616000//133056
        e["TAIL"].append([i+1, end, (end*133056+497)//616000-42])
        count = audit.COUNT+int(seq == first)*prefix
        e["MAC"].extend([[end-audit.BYTES-(count-1-j)*2304] for j in range(count)])
    times = [r[0] for r in e["MAC"]]
    gaps = [b-a for a, b in zip(times, times[1:])]
    size = len(times)
    e.update(WAIT=[[4000*done, 4000, done]], POST=[[int(cid != 0), owned, owned*4, flag, 2*int(cid != 0)+gap]],
             SLOT=[[2304, max(gaps), 0, size-1]], TOTAL=[[done, size, size*audit.BYTES, 24, 4, 4, 8000,
                       4000*done, done, lost, done, 0, done, int(cid != 0), owned]])
    return e


class FaultTests(unittest.TestCase):
    def evaluate(self, case, data):
        return audit.timing(case, data, lambda times,ns: 0)

    def test_schedule(self):
        for case in CASES:
            with self.subTest(case=case):
                result = self.evaluate(case, synthetic(case))
                seq = result["verified_full_ids"]
                self.assertEqual(seq[-5:], {"gap": list(range(11,16)), "reset": list(range(5,10))}
                                 .get(case, list(range(8,13))))
                self.assertEqual(sum(count for _, count in audit.chunks(result)), result["verified_packets"])
                self.assertNotIn(CASES[case][0], seq)
                self.assertEqual(audit.physical(case, seq[-1]), seq[-1]+int(case == "gap"))
                with self.assertRaises(ValueError):
                    audit.schedule(case, len(seq)-1)

    def test_reject(self):
        for case, field, index, var in (
                ("gap", "LOCK", 9, 1), ("gap", "PAIR", 10, 1), ("gap", "PAIR", 7, 3),
                ("gap", "CANCEL", 0, 0), ("gap", "CANCEL", 0, 4), ("gap", "POST", 0, 4),
                ("reset", "RESET", 0, 2), ("reset", "RESET", 0, 0), ("row239", "ABORT", 0, 1),
                ("row0", "CANCEL", 0, 3), ("row479", "CLEAR", 0, 3), ("row0", "FRAME", 2, 0),
                ("row239", "TAIL", 2, 1), ("row479", "MAC", 400, 0), ("row479", "TOTAL", 0, 11)):
            with self.subTest(case=case, field=field):
                data = synthetic(case)
                data[field][index][var] ^= 1
                with self.assertRaises(ValueError):
                    self.evaluate(case, data)

    def test_bad_source_and_paths(self):
        with self.assertRaises(ValueError):
            transform(b"vs=(row<2);")
        for name in ("../speed48_fault_20261227_053301", run.MODEL.name, "speed48_fault_1"):
            with self.assertRaises(ValueError):
                run.destination(name)

    def test_no_terminal_for_prefix_or_successor(self):
        for case in CASES:
            result = self.evaluate(case, synthetic(case))
            result["drain_prefix"] = 17
            groups = list(audit.chunks(result))
            self.assertEqual(groups[-1], (result["verified_full_ids"][-1]+1, 17))
            self.assertEqual([seq for seq, n in groups if n == audit.COUNT],
                             result["verified_full_ids"])
            if case == "row0":
                self.assertNotIn(7, [seq for seq, n in groups])
            if case == "gap":
                self.assertEqual(groups[1:3], [(6, 1066), (11, 1067)])

    def test_burst_and_unclassified_rejected(self):
        data = synthetic("gap")
        for window, bound in ((100000, 6), (1000000, 55), (4000000, 218)):
            with self.assertRaises(ValueError):
                audit.timing("gap", data, lambda times, ns: bound+1 if ns == window else 0)
        with self.assertRaises(ValueError):
            self.evaluate("gap", dict(data, ERROR=[[0, 0]]))
        with self.assertRaises(ValueError):
            self.evaluate("row0", data)


if __name__ == "__main__":
    unittest.main()
