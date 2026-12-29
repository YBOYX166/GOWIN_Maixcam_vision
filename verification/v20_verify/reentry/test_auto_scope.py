"""The motion policy commits before geometry. A veto cannot switch models."""
from unittest import TestCase, main
from unittest.mock import patch, Mock
import test_local_live as live
from test_stationary import CAM, burst, image
from geometry_v11.v20.reentry import stationary as st


class Scope(TestCase):
    def setUp(self):
        self.rays = live.Rays(live.grid())

    def test_motion_branches_do_not_retry_or_guess(self):
        for score, policy in ((1., "whole_frame"), (1.00001, "two_walls")):
            with patch.object(st, "measure_scope", return_value=score), \
                    patch.object(st, "reconstruct", return_value=(None, dict(combined="no_pair"))) as fn:
                raw = object()
                m, status = st.target(raw, live.CAM, self.rays)
                fn.assert_called_once_with(raw, live.CAM, rays=self.rays if score > 1. else None)
                self.assertEqual((m, status["support_policy"]), (None, policy))

    def test_stationary_uses_the_original_observations(self):
        raw = tuple(image(x["raw"]) for x in burst())
        before = st.reconstruct(raw, CAM)[0]
        self.assertIsNotNone(before)
        box, check = st.target(raw, CAM, self.rays)
        self.assertEqual(check["support_policy"], "whole_frame")
        self.assertTrue(check["perimeter"]["clear"])
        for key in ("dims", "xyz", "corners"):
            live.np.testing.assert_array_equal(box[key], before[key])

    def test_never_promote_unobserved_support(self):
        with patch.object(st, "measure_scope", return_value=.5), \
             patch.object(st, "reconstruct", return_value=({"dims": [1, 2, 3]}, {"floor_observed": False})):
            candidate, info = st.target(object(), live.CAM, self.rays)
            self.assertEqual((candidate, info["combined"]), (None, "unobserved_support"))

    def test_live_motion_veto_stops_before_second_solver(self):
        rx = live.Receiver(live.CAM, 42)
        for i, frame in enumerate(live.frames(live.Scene(1000, "print", 32, "regular", 790033)), 1):
            rx.emit(frame.tobytes(), i)
        for score, policy in ((1.1, "two_walls"), (.7, "whole_frame")):
            slot, trace = Mock(), {}
            slot.fit.side_effect = ValueError("veto")
            with patch.object(st, "measure_scope", return_value=score), \
                    patch.object(live.acquire, "cold", side_effect=ValueError("no_pair")) as fit:
                result, why, _ = live.acquire.initialize(
                    rx.geom, tuple(rx.ring), self.rays, trace=trace, refinement="refine",
                    temporal_guard=True, facet_slot=[], paired_floor=True, auto_scope=True, slot=slot)
            self.assertIsNone(result)
            self.assertEqual(trace.get("support_policy"), policy)
            self.assertEqual((slot.fit.call_count, fit.call_count, why),
                             (1, 0, "veto") if score > 1. else (0, 1, "no_pair"))

    def test_reject_invalid_motion(self):
        from geometry_v11.v19 import cold_extra
        with patch.object(cold_extra, "motion") as motion:
            for bad in (-1., float("inf"), float("nan")):
                motion.return_value.score = bad
                with self.assertRaisesRegex(ValueError, "invalid_motion"):
                    st.measure_scope(())


if __name__ == "__main__":
    main()
