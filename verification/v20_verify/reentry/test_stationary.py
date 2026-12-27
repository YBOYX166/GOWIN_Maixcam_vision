"""Static measurement through the workstation and failure paths. Synthetic only."""

from pathlib import Path
import json
import sys
from types import SimpleNamespace as NS
from unittest import TestCase, main
from unittest.mock import patch
import zlib

V = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(V / "v19_verify"))
from test_precision_action import CAM, DTYPE, burst, d
from test_flank import LowView, generate
from test_auto_v19 import Scene, sample
from geometry_v11 import dashboard
from geometry_v11.optics import native
from geometry_v11.studio import exposure_trigger, high_exposure, repeated
from geometry_v11.v19 import acquire, burst_fast, discover_planes, flank, precision_action
from geometry_v11.v20.reentry import stationary

d.cv2.setNumThreads(1)


def owner(*, registered=True, split=True, speed=42):
    def verify(frame):
        d.require(
            frame["cfg_epoch"] == 99
            and frame["calib_id"] == 8
            and zlib.crc32(frame["raw"]) == frame["crc32"],
            "invalid_frame",
        )

    geom = NS(wire=NS(epoch=99), capture_class=speed, cam=CAM, identity=verify)
    return NS(
        geom=geom,
        _registered=registered,
        auto=NS(refinement="refine", temporal_guard=True, open_faces=split),
    )


def image(payload):
    return d.np.frombuffer(payload, DTYPE).reshape(480, 640)


class Stationary(TestCase):
    def test_real_adapter_seals_eight_and_reuses_evidence(self):
        station = exposure_trigger.Trigger(owner())
        self.addCleanup(station.close)
        frames = list(burst())
        raw = [image(f["raw"]) for f in frames]
        key = d.digest(raw)
        # Force the portable reduction to count full sized allocations.
        with patch.object(burst_fast, "connect", return_value=None), patch.object(
            native, "Evidence", wraps=native.Evidence
        ) as builds, patch.object(precision_action, "reconstruct", side_effect=AssertionError("retry")):
            result, prev, ref = station._evaluate("measure", 11, frames, "synthetic")
            self.assertEqual(builds.call_count, 1)
        self.assertIsNone(prev)
        self.assertIsNone(ref)
        public = json.loads(dashboard.encode(result))
        self.assertEqual(public["outcome"], "solid")
        self.assertIsNotNone(public["contact"])
        self.assertFalse(public["live"] or public["accuracy_verified"])
        self.assertEqual([f["id"] for f in public["frames"]], list(range(101, 109)))
        visit = repeated.Visit.from_report(public, 11)
        self.assertTrue(d.np.allclose(visit.shape.spans, [315.0, 137.0, 166.0], rtol=0.05))
        self.assertEqual(key, d.digest(raw))
        for eye in ("raw_left", "raw_right"):
            last = raw[-1].copy()
            last[eye] = raw[0][eye]
            payload = last.tobytes()
            new = dict(frames[-1], raw=payload, crc32=zlib.crc32(payload), **{eye: last[eye]})
            bad, _, _ = station._evaluate("measure", 11, frames[:-1] + [new], "synthetic")
            self.assertEqual(bad["evidence"]["combined"], "repeated_eye")
            self.assertEqual((bad["outcome"], bad["face"], bad["box"]), ("rejected", None, None))
        with patch.object(stationary, "reconstruct", side_effect=AssertionError("before identity")):
            with self.assertRaisesRegex(ValueError, "invalid_frame"):
                station._evaluate("measure", 11, frames[:-1] + [dict(frames[-1], crc32=0)], "bad")

    def test_routing_and_no_retry(self):
        with patch.object(precision_action, "reconstruct", return_value="old") as old, patch.object(
            high_exposure, "reconstruct", return_value="blank"
        ), patch.object(stationary, "reconstruct", return_value=(None, {})) as new:
            for station in (owner(split=False), owner(registered=False), owner(speed=30)):
                self.assertEqual(high_exposure.estimate(station, None, CAM, []), "old")
            self.assertEqual(high_exposure.estimate(owner(), None, CAM, [object()]), "blank")
            self.assertEqual(high_exposure.estimate(owner(), None, CAM, []), (None, {}))
            self.assertEqual((old.call_count, new.call_count), (3, 1))

    def test_no_support_does_not_fabricate_contact(self):
        for scene, expected in (
            (Scene(750.0, 154.0, 244.0, 142.0), "walls_only"),
            (Scene(520.0, 184.0, 270.0, 118.0, yaw=0.0), "roof_and_wall"),
        ):
            render = scene.render()
            raw = [image(sample(render, k)) for k in range(8)]
            model, proof = stationary.reconstruct(raw, scene.cam)
            self.assertFalse(proof["floor_observed"])
            self.assertEqual(proof["source"], expected)
            self.assertNotIn("contact", proof)
            self.assertTrue(d.np.allclose(model["dims"], scene.dims, rtol=0.04))
            del raw
        bad = [image(sample(render, k, "no_depth")) for k in range(8)]
        self.assertIsNone(stationary.reconstruct(bad, scene.cam)[0])

    def test_rejects_unclosed_and_changed_surfaces(self):
        scene = LowView(roll=4.0)
        raw = generate(scene)

        def unresolved(*args, **kw):
            kw["wall_cache"].append(object())
            raise ValueError("unresolved_uprights")

        with patch.object(
            acquire.support, "fit", side_effect=ValueError("weak_floor_consensus")
        ), patch.object(discover_planes, "find", side_effect=unresolved), patch.object(
            flank, "solve", side_effect=AssertionError("open preview")
        ):
            box, proof = stationary.reconstruct(raw, scene.cam)
            self.assertIsNone(box)
            self.assertEqual(proof["combined"], "weak_floor_consensus")
        self.assertEqual(stationary.reconstruct(raw[:-1], scene.cam)[1]["combined"], "vga_burst")
        self.assertIsNone(stationary.reconstruct([raw[0].copy()] + raw[1:], scene.cam)[0])
        second = Scene(950.0, 122.0, 357.0, 184.0).render()
        raw[4:] = [image(sample(second, k)) for k in range(4, 8)]
        model, detail = stationary.reconstruct(raw, scene.cam)
        self.assertIsNone(model)
        self.assertEqual(detail["combined"], "moved_surface")


if __name__ == "__main__":
    main()
