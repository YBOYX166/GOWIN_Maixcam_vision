"""Short lifecycle tests for interrupted or untrusted synthetic joins."""

from pathlib import Path
import sys
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
from time import perf_counter
from concurrent.futures import Future

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "software/host_pc"))
from geometry_v11.v20.multi_chain import Angles, wire, tp


def profile(peer="127.0.0.1"):
    return wire.Profile(0x06000001, 1, 0x11223344, False, (peer, 52010))


def station(**kw):
    dummy = dict(
        source="1" * 64,
        grid_sha="2" * 64,
        mode="extent",
        confirmed=True,
        same_support=True,
        fixed=False,
        native_crc={},
        live_crc={},
    )
    return Angles(kw.pop("binding", profile()), {}, **{**dummy, **kw})


def picture(k):
    return NS(
        profile=profile(),
        seq=k,
        full=False,
        complete_s=perf_counter(),
        follows=lambda earlier, period: earlier.seq + 1 == k,
    )


class Gates(unittest.TestCase):
    def setUp(self):
        stub = patch.object(tp, "Book")
        self.book = stub.start().return_value
        self.addCleanup(stub.stop)

    def controller(self):
        a = station()
        self.addCleanup(a.close)
        return a

    def test_acknowledgement(self):
        for opts in (
            dict(confirmed=False),
            dict(same_support=False),
            dict(mode="upright"),
            dict(binding=profile("192.0.2.1")),
        ):
            with self.assertRaises(ValueError):
                station(**opts)
        self.book.add.assert_not_called()

    def test_gap_preempts_completed_job(self):
        a = self.controller()
        a.live(picture(5), None)
        r = Future()
        r.set_result((object(), {}, dict(eligible=True)))
        a.future = r
        self.assertEqual(a.live(picture(7), None), (False, False, False, "discontinuous_live"))
        self.assertFalse(a.audit)
        self.book.cut.assert_called_once()
        self.assertIsNone(a.report)
        self.assertFalse(a.live(picture(8), None)[0])

    def test_expired(self):
        a = self.controller()
        f = picture(21)
        f.complete_s -= 0.15
        self.assertEqual(a.live(f, None)[-1], "expired_live")
        self.book.cut.assert_called_once()

    def test_negatives_do_not_leave_ghosts(self):
        a = self.controller()
        a.screen = NS(active=lambda _: (False, False, "both_walls_required"))
        a.report = {"accepted": True, "current": False}
        self.assertFalse(any(a.live(picture(1), None)[:3]))
        self.assertEqual(a.retired[0]["seq"], 1)
        self.assertIsNone(a.screen)
        self.assertEqual(a.live(picture(2), None)[-1], "no_current_measurement")

    def test_8_plus_3_only(self):
        a = self.controller()
        with patch.object(tp, "mark", side_effect=lambda f: f.seq):
            for n in range(9, 24):
                a.live(picture(n), dict(fence=8, generation=1))
        self.assertEqual(a.armed[1], list(range(9, 17)))
        self.assertEqual([v.seq for v in a.armed[2]], [17, 18, 19])
        self.assertFalse(a.live(picture(24), dict(fence=23, generation=2))[0])
        self.assertEqual(a.failure, "overlap")
        self.assertIsNone(a.armed)

    def test_cancel_pending(self):
        a = self.controller()
        r = Future()
        a.future = r
        a.cut("abandoned")
        self.assertTrue(r.cancelled())
        self.assertIsNone(a.screen)
        self.assertIsNone(a.report)


if __name__ == "__main__":
    unittest.main()
