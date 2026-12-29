"""Small synthetic checks. No prediction files, labels or exposure archives."""
from copy import deepcopy
import unittest

if __package__:
    from . import audit_votes as audit
else:
    import audit_votes as audit

np, METHODS = audit.np, audit.METHODS


def review(fail=None, *, veto=False):
    rows = [dict(old="ok", full="ok", border="ok") for _ in range(3)]
    if fail:
        rows[1][fail] = "conflict"
    return dict(strict=not (veto or fail), reason="veto" if veto or fail else "ok", frames=rows)


def record(fail=None, *, veto=False):
    result = audit.proof(review(fail, veto=veto))
    for f in result["frames"]:
        f.update(sites=2, changed=0)
    return result


def groups():
    return {name:dict(scope="swap" if name in audit.SWAPS else "same",
                      stops=[{m:record() for m in METHODS} for _ in range(3)])
            for name in audit.GROUPS}


class Mask(unittest.TestCase):
    def test_only_legal_sparse_updates(self):
        frame = np.zeros((720, 1280), audit.a.wire.DTYPE)
        frame["disp_q"] = 640
        frame["conf"] = 0x83
        frame.flags.writeable = False
        x, y = np.array([24, 32]), np.array([0, 0])
        codes = {m:np.array([704, 640], "u2") for m in METHODS}
        codes["native"][0] = 640
        cam = dict(d_cx=0.)
        base, sparse = audit.samples(frame, cam, codes, x, y)
        q, flags = audit.alternative(base, sparse, METHODS[1])
        self.assertFalse(q.flags.writeable or flags.flags.writeable)
        self.assertIs(flags, base[1])
        self.assertEqual(int(np.count_nonzero(q != frame["disp_q"])), 1)
        self.assertTrue(np.all(flags == 0x82))
        self.assertTrue(np.all(frame["conf"] == 0x83))
        self.assertTrue(np.array_equal(audit.a.wire.reliable(*base),
                                       audit.a.wire.reliable(q, flags)))
        for value in (0, 1280, 6144, 65535):
            codes[METHODS[1]][0] = value
            with self.subTest(code=value), self.assertRaisesRegex(RuntimeError, "coverage_changed"):
                audit.samples(frame, cam, codes, x, y)
        self.assertEqual(int(sparse[2][METHODS[1]][0]), 704)
        with self.assertRaisesRegex(RuntimeError, "duplicate_or_reordered_sites"):
            audit.samples(frame, cam, codes, x[::-1], y)
        codes["native"][0] += 1
        with self.assertRaisesRegex(RuntimeError, "changed_native"):
            audit.samples(frame, cam, codes, x, y)

    def test_gate_receives_three_independent_planes_and_original_flags(self):
        sites = (np.array([0]), np.array([0]),
                 {k:np.array([640 if i == 0 else 704], "u2") for i, k in enumerate(METHODS)})
        tail = [((np.full((1, 1), 640, "u2"), np.full((1, 1), 0x82, "u1")), sites)
                for _ in range(3)]
        calls = []
        def fields(pairs, n):
            self.assertEqual(len(pairs), n)
            self.assertEqual(len({id(q) for q, _ in pairs}), 3)
            self.assertTrue(all(f is t[0][1] for (_, f), t in zip(pairs, tail, strict=True)))
            return pairs
        def one(model, cam, fields):
            calls.append([int(q[0, 0]) for q, _ in fields])
            return review("full" if calls[-1][0] == 640 else None)
        work = type("Original", (), {"_fields":staticmethod(fields), "_one":staticmethod(one)})
        rows = audit.check_stop({}, {}, tail, review("full"), work=work)
        self.assertEqual(calls, [[640]*3]+[[704]*3]*(len(METHODS)-1))
        self.assertFalse(rows["native"]["strict"])
        self.assertTrue(rows[METHODS[1]]["strict"])
        with self.assertRaisesRegex(RuntimeError, "changed_linked_review"):
            audit.check_stop({}, {}, tail, review(), work=work)


class AllCases(unittest.TestCase):
    def test_border_gate_and_whole_stop_veto_are_distinct(self):
        g, m = groups(), METHODS[1]
        same = [row for row in g.values() if row["scope"] == "same"]
        same[0]["stops"][1]["native"] = record("border")
        same[1]["stops"][2][m] = record("old")
        same[2]["stops"][0][m] = record(veto=True)
        result = audit.aggregate(g)
        native, trial = result["same"]["native"], result["same"][m]
        self.assertEqual((native["old_full"], native["border"], native["frames_ok"]),
                         (45, 44, 44))
        self.assertEqual((trial["frames"], trial["frames_ok"], trial["gained"], trial["lost"]),
                         (45, 44, 1, 1))
        self.assertEqual((trial["stops"], trial["stops_ok"], trial["strict"]), (15, 14, 13))
        self.assertEqual((trial["groups"], trial["groups_ok"], trial["groups_strict"]), (5, 4, 3))
        self.assertEqual(trial["transitions"]["groups_strict"], dict(gained=1, lost=2))
        self.assertTrue(same[2]["all_frames"][m])
        self.assertFalse(same[2]["all_strict"][m])
        swap = result["swap"][m]
        self.assertEqual((swap["frames"], swap["stops"], swap["groups"]), (18, 6, 2))

    def test_refusals_and_missing_rows_cannot_disappear(self):
        denied = review("border")
        with self.assertRaisesRegex(RuntimeError, "inconsistent_strict"):
            audit.proof(dict(denied, strict=True))
        with self.assertRaisesRegex(RuntimeError, "invalid_tail"):
            audit.proof(dict(denied, frames=denied["frames"][:2]))
        short = groups()
        short[audit.GROUPS[-1]]["stops"].pop()
        with self.assertRaisesRegex(RuntimeError, "wrong_denominator"):
            audit.aggregate(short)
        with self.assertRaisesRegex(RuntimeError, "missing_holdout"):
            audit.replay(iter(()), {})

    def test_empty_is_only_a_pinned_control(self):
        original = dict(accepted=False, identity="blocked", legacy=False, vetoes=["live_veto"])
        old = dict(input=audit.PARENT, diagnostic_only=True, results={})
        g = groups()
        for name, row in g.items():
            row.update(parent=deepcopy(original), empty=dict(replayed=False, proposed=True, strict=False))
            old["results"][name.replace("/", "_")] = dict(
                original, same=row["scope"] == "same", wrong_merge=False,
                false_empty=True, empty_confirmed=False)
        audit.compare_reference(g, old)
        g[audit.GROUPS[0]]["empty"]["replayed"] = True
        with self.assertRaisesRegex(RuntimeError, "changed_original_status"):
            audit.compare_reference(g, old)


if __name__ == "__main__":
    unittest.main()
