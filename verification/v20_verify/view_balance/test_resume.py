"""Use a tiny fake development record, never the archived pixels or scores."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from predict_balance import checkpoint


class Resume(unittest.TestCase):
    def test_incomplete_write_or_algorithm_change(self):
        uid = "e"*64
        with TemporaryDirectory() as tmp:
            work = Path(tmp).resolve()
            self.assertIsNone(checkpoint(work, uid, "before"))
            data = {"value": 4.}
            self.assertEqual(checkpoint(work, uid, "before", data), data)
            self.assertEqual(checkpoint(work, uid, "before"), data)
            with self.assertRaisesRegex(ValueError, "checkpoint_changed"):
                checkpoint(work, uid, "after")
            with self.assertRaises(FileExistsError):
                checkpoint(work, uid, "before", data)
            path = work / (uid + ".json")
            raw = json.loads(path.read_bytes())
            raw["data"]["row"]["value"] = -1.
            path.write_text(json.dumps(raw), encoding="ascii")
            with self.assertRaisesRegex(ValueError, "checkpoint_changed"):
                checkpoint(work, uid, "before")
            path.write_bytes(b"{")
            with self.assertRaises(ValueError):
                checkpoint(work, uid, "before")

    def test_renamed_result(self):
        a, b = "0"*64, "1"*64
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            checkpoint(root, a, "version", {"reason": "fixture"})
            (root / (b + ".json")).write_bytes((root / (a + ".json")).read_bytes())
            with self.assertRaisesRegex(ValueError, "checkpoint_changed"):
                checkpoint(root, b, "version")
            with self.assertRaisesRegex(ValueError, "bad_exposure"):
                checkpoint(root, "../invalid", "version")


if __name__ == "__main__":
    unittest.main()
