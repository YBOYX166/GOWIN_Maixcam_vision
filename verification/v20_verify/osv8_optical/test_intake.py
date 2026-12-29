"""Anonymous fixture tests. No real captures, no simulator or external processes."""
import contextlib
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import inspect_osv8 as app
import score_dev as grade
from read_pixels import collect, grid, np, cv2
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from test_field import fake

NAME = "set_1234567890abcdef"


def provision(directory, dimensions=(286, 137, 166), angles=(23, 46, 69)):
    place = directory/NAME
    place.mkdir()
    plan = collect.setup("PrivateBoxAlpha", 1000, 425, 952, dimensions, dimensions,
                         "normal", "textured_carton", grid.FIT_SHA)
    collect.plain(place/"plan.json", plan)
    for i, yaw in enumerate([None, *angles]):
        collect.save(place, plan, i, yaw, collect.analyze(fake(21*i + 1)))
    return place


def offline_group(self, raw):
    payload, data = grid._pack(raw, self.grid, self.maps)
    rows, _ = grid._outputs(data, bytes(8*480*640*3))
    return rows, dict(frames=8, input_sha256=sha256(payload).hexdigest(),
                      binding_sha256=self.seal, hardware_depth=False,
                      transport_verified=False, accuracy_verified=False,
                      depth_source="E98_STOCK_VERILATOR")


class Intake(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        directory = Path(folder.name).resolve()
        self.group = provision(directory)
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        for target, name, value in ((collect, "DATA", directory),
                                    (app, "OUTPUT", directory/"out"),
                                    (grid.Context, "run", offline_group),
                                    (app, "check_resources", lambda: None),
                                    (grid, "_execute", mock.Mock(side_effect=AssertionError("no model")))):
            stack.enter_context(mock.patch.object(target, name, value))

    def test_reject_other_roots_bad_names_and_modified_image(self):
        for s in [None, NAME+".", "../"+NAME, "blind_eval", "C:/"+NAME, NAME.upper()]:
            with self.subTest(s=s), self.assertRaisesRegex(ValueError, "one_local_set"):
                app.reader.load(s)
        p = self.group/"02_pose"/"L_05.png"
        p.write_bytes(p.read_bytes()+b"\0")
        with self.assertRaises(ValueError):
            app.reader.load(NAME)

    def test_no_image_before_all_four_splits(self):
        p = self.group/"03_pose"/"meta.json"
        data = json.loads(p.read_bytes())
        data.update(split="blind_eval")
        p.write_text(json.dumps(data))
        with mock.patch.object(cv2, "imdecode", side_effect=AssertionError("unexpected decode")):
            with self.assertRaisesRegex(ValueError, "not_a_development_set"):
                app.reader.load(NAME)

    def test_no_label_pass_or_reversed_eyes(self):
        shot = app.reader.load(NAME)
        self.assertFalse(shot.raw.flags.writeable)
        self.assertEqual(set(vars(shot)), {"pixels_sha256", "receipt_sha256", "raw"})
        for group in range(4):
            for i, frame in enumerate(fake(21*group+1)):
                for side in range(2):
                    np.testing.assert_array_equal(shot.raw[group, i, side], frame[f"cam{side+1}"])
        with tempfile.TemporaryDirectory() as dest:
            parent = Path(dest).resolve()
            provision(parent, (305, 99, 97), (31, 55, 75))
            with mock.patch.object(collect, "DATA", parent):
                b = app.reader.load(NAME)
                self.assertEqual(shot.pixels_sha256, b.pixels_sha256)
                self.assertNotEqual(shot.receipt_sha256, b.receipt_sha256)
                with self.assertRaisesRegex(ValueError, "capture_changed"):
                    shot.verify(NAME)

    def test_local_print_without_verilator(self):
        with mock.patch.object(grid, "bind", side_effect=AssertionError("unnecessary lock")):
            report = app.inspect(NAME)
        body = app.dump(report)
        self.assertNotIn(NAME.encode(), body)
        self.assertNotIn(b"PrivateBox", body)
        self.assertEqual(report["report"]["supported_pairs"], 0)
        self.assertFalse(app.OUTPUT.exists())

    def test_anonymous_end_to_end_no_depth_cannot_be_accepted(self):
        with contextlib.redirect_stdout(io.StringIO()):
            seal = app.predict(NAME)
        file, = app.OUTPUT.iterdir()
        self.assertNotIn(NAME.encode(), file.read_bytes())
        self.assertNotIn(b"PrivateBox", file.read_bytes())
        with self.assertRaisesRegex(ValueError, "already_predicted"):
            app.predict(NAME)
        with self.assertRaisesRegex(ValueError, "prediction_changed"):
            grade.score(NAME, "f"*64)
        out = grade.score(NAME, seal)
        self.assertEqual(out["scores"]["returned"], 0)
        self.assertEqual(out["scores"]["total"], 3)
        self.assertFalse(out["accepted"] or out["scores"]["joint_pass"])
        row = json.loads(file.read_bytes())
        row["traces"][1], row["traces"][2] = row["traces"][2], row["traces"][1]
        changed = app.dump(row)
        file.write_bytes(changed)
        with self.assertRaisesRegex(ValueError, "changed_order"):
            grade.score(NAME, sha256(changed).hexdigest())

    def test_score_retains_original_bad_range_and_missing(self):
        plan = json.loads((self.group/"plan.json").read_bytes())
        common = dict(dims_mm=plan["dims_mm"], volume_cm3=.001*math.prod(plan["dims_mm"]))
        poses = [dict(ok=True, range_mm=plan["range_mm"]*k, **common) for k in (1., 1.022, 1.)]
        result = dict(poses=poses, reference_ok=True, candidate_common=dict(repeat_only=True, **common))
        score = grade.compare(result, plan)
        self.assertAlmostEqual(score["common"]["error_pct"][-1], 2.2)
        self.assertFalse(score["joint_pass"])
        self.assertEqual(score["independent_passes"]["all_five"], 2)
        poses[-1] = dict(ok=False, reason="low_support")
        with self.assertRaisesRegex(ValueError, "incomplete_views"):
            grade.compare(result, plan)
        score = grade.compare(dict(result, candidate_common=None), plan)
        self.assertIsNone(score["common"])
        self.assertEqual(score["independent_passes"]["sides"], 2)
        self.assertEqual(score["total"], 3)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    unittest.main()
