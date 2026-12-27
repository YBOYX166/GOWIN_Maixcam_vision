"""Tiny receipt/entry checks, no measurement files."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import anchor_score
import anchor_trials as trial


class Receipts(unittest.TestCase):
    def test_score_options(self):
        h = "8"*64
        with patch.object(anchor_score, "grade", autospec=True) as grade:
            anchor_score.main(["prediction_unit",h])
            grade.assert_called_once_with("prediction_unit",h)

    def test_only_matching_completed_groups(self):
        with TemporaryDirectory() as raw:
            folder = Path(raw).resolve()
            key = dict(step=1, code="a"*64, source="b"*64)
            data = dict(index=7, synthetic=True)
            self.assertIsNone(trial.checkpoint(folder, key))
            self.assertEqual(trial.checkpoint(folder, key, data), data)
            self.assertEqual(trial.checkpoint(folder, key), data)
            with self.assertRaisesRegex(RuntimeError, "no_overwrite"):
                trial.checkpoint(folder, key, data)
            for item in ("code","source"):
                with self.assertRaisesRegex(RuntimeError, "unusable_checkpoint"):
                    trial.checkpoint(folder, dict(key, **{item:"c"*64}))
            file = folder/"step_01.json"
            d = json.loads(file.read_bytes())
            d["payload"]["data"]["index"] = 0
            file.write_bytes(trial.canonical(d))
            with self.assertRaisesRegex(RuntimeError, "unusable_checkpoint"):
                trial.checkpoint(folder, key)


if __name__ == "__main__":
    unittest.main()
