"""Single-slot integrity, ownership, withdrawal and live numerical parity."""
from unittest import TestCase, main
from unittest.mock import patch
from types import SimpleNamespace

import test_local_live as live
from geometry_v11.v20.reentry import cold_slot
from geometry_v11.v19 import work_cut

np, ac = live.np, live.acquire


class SlotTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.range_grid = live.grid()
        cls.rays = live.Rays(cls.range_grid)
        cls.rx = live.Receiver(live.CAM, 42)
        render = live.Scene(1000, "print", 32, "regular", 790033)
        for index, image in enumerate(live.frames(render), 1):
            cls.rx.emit(image.tobytes(), index)
        cls.frames = tuple(cls.rx.ring)
        assert len(cls.frames) == 8
        cls.raw, cls.keys = ac.verified(cls.rx.geom, cls.frames)
        cls.box = cold_slot.Slot(cls.range_grid)
        cls.addClassCleanup(cls.box.close)

    def obtain(self, isolated=True):
        trace = {}
        candidate, reason, _ = ac.initialize(
            self.rx.geom, self.frames, self.rays, refinement="refine", uprights=False,
            temporal_guard=True, facet_slot=[], paired_floor=True, trace=trace,
            slot=self.box if isolated else None)
        self.assertIsNotNone(candidate, reason)
        self.assertEqual(candidate.eye_keys, self.keys)
        self.assertTrue(trace["local_certified"])
        self.assertEqual("process_fit_ms" in trace, isolated)
        return candidate

    def test_release_inputs_are_identical(self):
        direct, separate = self.obtain(False), self.obtain()
        self.assertEqual(direct.provenance, separate.provenance)
        for key in ("dims", "xyz", "corners", "left", "right"):
            np.testing.assert_array_equal(direct.proposal[key], separate.proposal[key])
        for key in ("x", "y", "seed", "reference"):
            np.testing.assert_array_equal(getattr(direct.lock.engine.patch, key),
                                          getattr(separate.lock.engine.patch, key))
        self.assertFalse(self.box._pixels.view("u1").any())

    def test_retired_worker_drains_without_publishing(self):
        def interrupt(stage):
            if stage in ("slot_fit", "slot_return"):
                raise work_cut.Retired(stage)
        result = ac.initialize(self.rx.geom, self.frames, self.rays, checkpoint=interrupt,
                               refinement="refine", temporal_guard=True, facet_slot=[],
                               paired_floor=True, slot=self.box)
        self.assertEqual(result[:2], (None, "withdrawn"))
        self.assertFalse(self.box._pixels.view("u1").any())
        self.obtain()

    def test_corrupt_slot_wrong_grid_and_pending_job(self):
        tag = cold_slot._fingerprint(self.raw)
        a = np.stack(self.raw)
        a[0, 0, 0]["raw_right"] ^= 1
        a.flags.writeable = False
        with self.assertRaisesRegex(RuntimeError, "slot_changed"):
            cold_slot._guard(a, tag)
        with self.assertRaisesRegex(ValueError, "grid_mismatch"):
            self.box.fit(self.raw, live.CAM, SimpleNamespace(signature="wrong"), {}, lambda _: None)
        with self.box._busy, self.assertRaisesRegex(RuntimeError, "overlap"):
            self.box.fit(self.raw, live.CAM, self.rays, {}, lambda _: None)

    def test_identity_before_any_transfer(self):
        wrong = [dict(a) for a in self.frames]
        wrong[1]["crc32"] = wrong[0]["crc32"]
        with patch.object(self.box, "fit", side_effect=AssertionError("unverified")):
            result = ac.initialize(self.rx.geom, wrong, self.rays, refinement="refine",
                                   temporal_guard=True, facet_slot=[], paired_floor=True,
                                   slot=self.box)
        self.assertIsNone(result[0])


if __name__ == "__main__":
    main()
