"""Synthetic E99 live admission and withdrawal, with no receiver or archive I/O."""
from concurrent.futures import Future
from itertools import islice
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"v19_verify"))
import precision_scenes
from precision_scenes import CAM, DTYPE, Scene, frames, np
from test_auto_v19 import Receiver, grid, verify
from geometry_v11.quality.scoped_motion import Rays
from geometry_v11.studio import high_exposure
from geometry_v11.v19 import acquire, discover_planes, session
from geometry_v11.v20.reentry import exterior, line_light, local, stationary


def inline(fn, *args, **kwargs):
    """Finish the real search synchronously, still collect it on the next update."""
    future = Future()
    future.set_result(fn(*args, **kwargs))
    return future


class LocalLive(TestCase):
    @classmethod
    def setUpClass(cls):
        # Each eye sees the common physical scene from a different origin.
        # Use independently rendered noise for the first two new challenges.
        cls.scene = Scene(1000, "print", 32, "regular", 790033)
        cls.seed = tuple(a.tobytes() for a in frames(cls.scene))
        new = Scene(1000, "print", 32, "regular", 790034)
        cls.fresh = tuple(a.tobytes() for a in islice(frames(new), 3))
        # Move the physical box, keeping the ground, both cameras and rig fixed.
        h, up, forward, center, axes = precision_scenes.placement(new)
        displaced = h, up, forward, center+[42., 0., 0.], axes
        with patch.object(precision_scenes, "placement", return_value=displaced):
            cls.moved = next(frames(new)).tobytes()

    def setUp(self):
        self.rx = Receiver(CAM, 42)
        self.now = 0.
        clock = SimpleNamespace(perf_counter=lambda: self.now)
        self.enterContext(patch.object(session, "time", clock))

    def controller(self):
        auto = session.Automatic(self.rx.geom, grid(), refinement="refine",
                                 temporal_guard=True, open_faces=True)
        self.addCleanup(auto.close)
        self.assertFalse(auto.paired_floor)
        auto.paired_floor = True
        self.enterContext(patch.object(auto.pool, "submit", new=inline))
        # The button's static result is never a route to automatic publication.
        for obj, name in ((stationary, "reconstruct"), (high_exposure, "evaluate")):
            self.enterContext(patch.object(obj, name, side_effect=AssertionError("static report")))
        return auto

    def emit(self, raw, k, segment=1):
        args = self.rx.emit(raw, k, segment=segment)
        self.now = k/42.
        args[0][-1]["seconds"] = self.now
        return args

    def warm(self, auto, seed):
        for k, raw in enumerate(seed, 1):
            args = self.emit(raw, k)
            verify(auto.update(*args), args, ("waiting",) if k < 8 else ("discovering",))
        self.assertEqual(auto.stats["local_attempts"], 1)
        candidate, reason, _ = auto.job.result()
        self.assertIsInstance(candidate, acquire.Confirm, reason)
        self.assertTrue(auto.pending.trace["local_certified"])
        self.assertIsNone(auto.live)
        self.assertFalse(auto.stats["published"])
        return candidate

    def challenge(self, auto, candidate):
        with patch.object(candidate, "challenge", wraps=candidate.challenge) as checked:
            for k, expected in ((9, "checking"), (10, "live")):
                args = self.emit(self.fresh[k-9], k)
                result = auto.update(*args)
                verify(result, args, (expected,))
                self.assertEqual(checked.call_count, k-8)
                self.assertEqual(checked.call_args.args[-1]["frame_id"], k)
                self.assertEqual(auto.stats["published"], int(k == 10))
        self.assertEqual((result["initial"], result["support"]), (8, 2))
        self.assertIsNot(result["box"], candidate.proposal)
        self.assertTrue(result["box"]["evidence"]["two_walls_confirmed"])

    def test_two_new_challenges_then_generation_reset(self):
        auto = self.controller()
        candidate = self.warm(auto, self.seed)
        self.challenge(auto, candidate)
        self.rx.ring.clear()
        args = self.emit(self.fresh[2], 12, segment=2)
        with patch.object(candidate, "challenge", side_effect=AssertionError("old anchor")):
            verify(auto.update(*args), args, ("waiting",))
        self.assertIsNone(auto.live)
        self.assertIsNone(auto.geometry)
        self.assertEqual(auto.votes, 0)
        self.assertEqual(auto.stats["published"], 1)

    def test_new_segment_retires_unclaimed_search(self):
        auto = self.controller()
        self.warm(auto, self.seed)
        self.rx.ring.clear()
        args = self.emit(self.fresh[0], 10, segment=2)
        verify(auto.update(*args), args, ("waiting",))
        self.assertIsNone(auto.live)
        self.assertIsNone(auto.job)
        self.assertEqual(auto.stats["orphaned"], 1)
        self.assertFalse(auto.stats["challenged"])

    def test_remote_change_requires_guard_and_moving_box_withdraws(self):
        # Distractor in the top left, outside the projected box in either eye.
        first = np.frombuffer(self.seed[0], DTYPE).reshape(480, 640).copy()
        for name in ("raw_left", "left"):
            first[name][44:62, 45:63] ^= 255
        auto = self.controller()
        candidate = self.warm(auto, (first.tobytes(), *self.seed[1:]))
        self.assertIsInstance(candidate.guard, line_light.Guard)
        self.challenge(auto, candidate)
        args = self.emit(self.moved, 11)
        with patch.object(candidate.lock, "update", side_effect=AssertionError("bypassed motion veto")):
            result = auto.update(*args)
        verify(result, args, ("lost",))
        self.assertIn(result["reason"], ("motion_at_object", "broad_motion"))
        self.assertIsNone(auto.live)
        self.assertEqual(auto.stats["withdrawn"], 1)
        self.assertEqual(auto.stats["published"], 1)

    def test_registration_and_mode_gates(self):
        for k, raw in enumerate(self.seed, 1):
            self.emit(raw, k)
        options = dict(paired_floor=True, rays=Rays(grid()), facet_slot=[],
                       refinement="refine", temporal_guard=True)
        for change, reason in ((dict(facet_slot=None), "local_measure_only"),
                               (dict(compact=True), "local_measure_only"),
                               (dict(rays=object()), "local_measure_only"),
                               (dict(temporal_guard=False), "invalid_facet_slot"),
                               (dict(refinement="seed"), "invalid_facet_slot"),
                               (dict(rays=None), "invalid_facet_slot")):
            with self.subTest(fields=list(change)), patch.object(acquire, "cold", side_effect=AssertionError):
                result, code, _ = acquire.initialize(self.rx.geom, tuple(self.rx.ring),
                                                     **dict(options, **change))
                self.assertEqual((result, code), (None, reason))
        other = Receiver(CAM, 30)
        for k, raw in enumerate(self.seed, 1):
            other.emit(raw, k)
        with patch.object(acquire, "cold", side_effect=AssertionError("wrong rate")):
            result, code, _ = acquire.initialize(other.geom, tuple(other.ring), **options)
            self.assertEqual((result, code), (None, "invalid_facet_slot"))
        # Even a direct call with default uprights=True must not try a wall-only fallback.
        with patch.object(local.ground, "fit", side_effect=ValueError("no_ground_direction")), \
                patch.object(discover_planes, "find", side_effect=AssertionError("inferred floor")):
            result, code, _ = acquire.initialize(self.rx.geom, tuple(self.rx.ring), **options)
            self.assertEqual((result, code, options["facet_slot"]), (None, "no_ground_direction", []))

    def test_competition_exterior_and_fold_veto_precede_confirm(self):
        for k, raw in enumerate(self.seed, 1):
            self.emit(raw, k)
        rays = Rays(grid())
        certify = local.certify

        def failed_fold(initial, reviewed):
            # Force the dense-fold recheck after refinement, without changing
            # the cold nomination, camera data or either geometric fit.
            initial.trace["dense_fold"] = {}
            with patch.object(local.fold, "confirm", side_effect=ValueError("single_plane_explains_corner")):
                return certify(initial, reviewed)

        for module, fn, reason, inject in (
                (acquire.track_seed, "pairs", "competing_solids", None),
                (exterior, "verify", "unverified_contour", None),
                (local, "certify", "single_plane_explains_corner", failed_fold)):
            with self.subTest(reason=reason), patch.object(module, fn, side_effect=inject or ValueError(reason)) as veto, \
                    patch.object(acquire, "Confirm", side_effect=AssertionError("unsafe candidate")):
                trace, slot = {}, []
                result, code, _ = acquire.initialize(
                    self.rx.geom, tuple(self.rx.ring), rays, trace=trace, paired_floor=True,
                    facet_slot=slot, uprights=False, refinement="refine", temporal_guard=True)
                veto.assert_called_once()
                self.assertEqual((result, code, slot), (None, reason, []))
                self.assertNotIn("local_certified", trace)


if __name__ == "__main__":
    main()
