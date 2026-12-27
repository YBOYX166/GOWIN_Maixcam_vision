"""Book lifetime tests with stand-in arrays. No media, transport or native build."""
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import patch
import sys
import weakref

sys.path.insert(0, str(Path(__file__).resolve().parents[3]/"software/host_pc"))
from geometry_v11.v20.requested import book as m
from geometry_v11.v20 import wire

CAM = dict(width=1280, height=720, cx=640., cy=360., fx=1100., fy=1100.,
           baseline_mm=31., d_cx=.1)


class Plane:
    pass


def fixture():
    profile = wire.Profile(0x06000001, 1, 0x2520abba, True, ("127.0.0.1", 6160))
    b = m.CaptureBook(profile, CAM, source="a"*64, grid_sha="b"*64)
    refs = []
    for k in range(3):
        prep = Plane()
        q, c = Plane(), Plane()
        refs.append(tuple(weakref.ref(z) for z in (prep, q, c)))
        b.windows.append((k*130+7, True))
        b.visits.append((k, prep, ({"disp_q":q, "conf":c},), {"visit_sha":str(k)}))
    return b, refs


class Retire(TestCase):
    def test_seal_then_release(self):
        b, refs = fixture()
        def freeze(items, **kw):
            self.assertEqual(items, [r[0]() for r in refs])
            return SimpleNamespace(digest="c"*64)
        def review(p, data, **kw):
            self.assertTrue(all(r[0]() is None for r in refs))
            self.assertEqual(data, [[(r[1](), r[2]())] for r in refs])
            self.assertTrue(kw["independent"])
            return dict(reason="unobserved_scale", accepted=False)
        # Plain functions avoid mocks holding references to the arguments.
        with patch.object(m.constrained, "freeze", freeze), patch.object(m.constrained, "review", review):
            result = b.solve("extent", confirmed=True, same_support=True)
        self.assertTrue(all(ref() is None for row in refs for ref in row))
        self.assertEqual(result["evidence"]["visit_sha"], ["0","1","2"])
        self.assertEqual(result, b.solve("extent", confirmed=True, same_support=True))
        result["accepted"] = True
        self.assertFalse(b.outcome["accepted"])
        b.cut("stopped")
        with self.assertRaisesRegex(ValueError, "explicit_diagnostic"):
            b.solve("extent", confirmed=True, same_support=True)

    def test_moved_keeps_only_proof(self):
        b, refs = fixture()
        b.visits[1] = (1, None, (), b.visits[1][3])
        self.assertEqual(b.solve("extent", confirmed=True, same_support=True)["reason"], "moving_stop")
        self.assertEqual([k[0] for k in b.visits], [0,1,2])
        self.assertTrue(all(ref() is None for row in refs for ref in row))

    def test_cut_at_seal_is_terminal(self):
        b, _ = fixture()
        def cancel(*a, **kw):
            b.cut("source_reset")
            return SimpleNamespace(digest="c"*64)
        with patch.object(m.constrained, "freeze", cancel), patch.object(m.constrained, "review") as f:
            with self.assertRaisesRegex(ValueError, "cancelled"):
                b.solve("extent", confirmed=True, same_support=True)
            f.assert_not_called()
        self.assertEqual(b.abort, "source_reset")
        self.assertIsNone(b.outcome)
        self.assertEqual(b.visits, [])


if __name__ == "__main__":
    main()
