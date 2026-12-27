"""Small optical and protocol checks. No trial executable or full image set."""
import unittest
from pathlib import Path
from unittest.mock import patch

import material_reader
import protocol as io
from protocol import np
import stage
from radiance import exposures
from recipe import create


class SparseEye:
    """Exercise the fitted lens on a sparse set of native ray coordinates."""
    def __init__(self, eye):
        self.eye = eye
        self.c = eye.c

    def unit_z(self, uv):
        return self.eye.unit_z((uv+.5)*8.-.5)


class Materials(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, ref, _ = io.fixture()
        cls.eyes = stage.eyes(ref, "fitted")
        cls.cam = io.optics(ref)
        cls.small = [SparseEye(eye) for eye in cls.eyes]

    def test_matched_controls(self):
        plan = create(971, 3000, self.eyes)
        blocks = {g["material"]:plan["slots"][4*g["group"]:4*g["group"]+4] for g in plan["groups"]}
        self.assertEqual(set(blocks), {"A", "B", "C"})
        self.assertEqual(len({v["noise_key"] for v in plan["slots"]}), 12)
        diffs = []
        for a, b, c in zip(*[blocks[k][:3] for k in "ABC"], strict=True):
            first, second, third = (s["object"] for s in (a, b, c))
            self.assertEqual(first["corners"], second["corners"])
            self.assertEqual(first["xyz"], third["xyz"])
            self.assertEqual(first["dims"][::2], third["dims"][::2])
            diffs.append(first["dims"][1] != third["dims"][1])
            self.assertFalse(first["repeated"] or third["repeated"])
            self.assertTrue(second["repeated"])
        self.assertEqual(sum(diffs), 1)
        for g in plan["groups"]:
            block = blocks[g["material"]]
            self.assertIsNone(block[3]["object"])
            count = len({s["object"]["identity"] for s in block[:3]})
            self.assertEqual(count == 1, g["same_object"])

    def test_all_apertures(self):
        for seed in (0, 1, 45, 4567, 71130):
            for tier in (1000, 2000, 3000):
                p = create(seed, tier, self.eyes)
                origin = np.asarray(p["common"]["midpoint"])
                rotation = np.asarray(p["common"]["rotation"])
                for item in p["slots"]:
                    b = item["object"]
                    if b is None:
                        continue
                    xyz = np.asarray(b["corners"])
                    self.assertAlmostEqual(np.linalg.norm(xyz.mean(0)-origin), b["rig_range_mm"])
                    local = (xyz-origin)@rotation
                    np.testing.assert_allclose(local[::2, 1], p["common"]["elevation"], atol=1.e-9)
                    io.hd_probe.geometry(b, self.cam)
                    for eye in self.eyes:
                        uv = eye.native(xyz[:, :2], xyz[:, 2])
                        self.assertGreater(uv.min(), 3.)
                        self.assertGreater((np.array([io.W, io.H])-uv).min(), 3.)

    def test_small_rays_without_disparity(self):
        p = create(1009, 2000, self.eyes)
        def sequence(slot):
            return list(exposures(p["common"], slot, self.small, shape=(90, 160)))
        frames = sequence(p["slots"][0])
        again = sequence(p["slots"][0])
        empty = sequence(p["slots"][3])
        self.assertEqual(len(frames), 11)
        codes = set()
        for frame, same in zip(frames, again, strict=True):
            self.assertEqual(frame.shape, (90, 160, 2))
            self.assertEqual(frame.dtype, np.uint8)
            self.assertTrue(np.array_equal(frame, same))
            codes.update(frame[:, :, k].tobytes() for k in (0, 1))
        self.assertEqual(len(codes), 22)
        self.assertGreater((abs(np.mean(frames, 0)-np.mean(empty, 0)) > 22.).sum(), 120)
        self.assertLess(sum(np.std(frames, axis=0).mean(axis=(0, 1))), 10.)

    def test_bad_slot_names(self):
        for name in ("other", "material_../other", "material_/2", "material_"):
            with self.assertRaises(RuntimeError):
                io.root(name)
        for index in (-1, 12, 4.5, False):
            with self.assertRaises(RuntimeError):
                io.location(Path("."), index)

    def test_resume_keeps_existing(self):
        with patch("protocol.root", return_value=Path("memory")), \
             patch("protocol.location") as slot, patch("protocol.validate"), \
             patch("protocol.verify_slot", return_value="ok"), \
             patch("stage.prepare") as prep, patch("stage.run") as run:
            slot.return_value.__truediv__.return_value.exists.return_value = True
            stage.one("unused", 1)
            prep.assert_not_called()
            run.assert_not_called()

    def test_anonymous_reader_order_and_replay(self):
        path = Path("never-opened")
        manifest = dict(kind=io.KIND, group=1, slots=["a", "b", "c", "d"], initial="P")
        bad = False

        def guarded(p):
            if p.name == "receipts_1.json":
                return manifest
            self.assertEqual(p.name, "data.json")
            tag = "-" if bad else p.parent.name
            return {"eyes":[[f"{tag}-{t}-L", f"{tag}-{t}-R"] for t in range(11)]}

        with patch("protocol.root", return_value=path), patch("protocol.read", side_effect=guarded), \
             patch("protocol.digest", return_value="P"), patch("protocol.verify_slot"), \
             patch("protocol.location", side_effect=lambda f, i:f/str(i)), \
             patch("protocol.validate", return_value=(None, None, {"cam":self.cam})), \
             patch.object(np, "memmap", return_value=np.zeros((11, 2, 2), dtype=io.wire.DTYPE)):
            with self.assertRaisesRegex(RuntimeError, "receipt mismatch"):
                next(material_reader.load("unused", "wrong", 1))
            output = list(material_reader.load("unused", "P", 1))
            self.assertEqual([v[0] for v in output], [4, 5, 6, 7])
            self.assertEqual([v[-1] for v in output], manifest["slots"])
            bad = True
            with self.assertRaisesRegex(RuntimeError, "different exposure"):
                list(material_reader.load("unused", "P", 1))


if __name__ == "__main__":
    unittest.main()
