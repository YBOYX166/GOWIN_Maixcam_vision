"""Synthetic 06 -> 07 replay. No board, real field folders, GUI or project data."""
from contextlib import redirect_stdout
from hashlib import sha256
import io
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"teammate_field_kit/v20"))
import record as f
import pose_advice as guide
from record import np, cv2
from test_pose_check import _background, _view


def enlarge(pair):
    return tuple(cv2.resize(a, (640, 480), interpolation=cv2.INTER_LINEAR) for a in pair)


def window(pair, first):
    rng = np.random.default_rng(first)
    for seq in range(first, first+8):
        l, r = (np.clip(a.astype("i2")+rng.integers(-1, 2, size=a.shape, dtype="i2"),
                        0, 255).astype("u1") for a in pair)
        yield dict(source="osv8", frame_id=seq, cam1=l, cam2=r, rows=480,
                   flip_hw=None, ae_locked=None, skew_ms=None)


def inventory(parent):
    return {p: sha256(p.read_bytes()).digest() for p in parent.rglob("*") if p.is_file()}


class Preflight(unittest.TestCase):
    def setUp(self):
        cv2.setNumThreads(1)
        base = _background()
        self.frames = [enlarge(base)] + [enlarge(_view(base, p, n))
                                         for n, p in enumerate((0, 1, 0))]

    def test_review_before_and_after_never_changes_completeness(self):
        fit = "e"*64
        plan = f.setup("TestR", 1000, 405, 963, [291, 160, 200], [292, 160, 201],
                       "normal", "textured_carton", fit)
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()) as log:
            parent = Path(temp).resolve()
            root = parent/("set_"+"d"*16)
            root.mkdir()
            f.plain(root/"plan.json", plan)
            for i, (pair, yaw) in enumerate(zip(self.frames, (None, 32., 52., 72.))):
                before = []
                f.audit(root, fit, partial=True, checked=before)
                obs = f.analyze(list(window(pair, 30*i+1)))
                snapshot = inventory(parent)
                state = guide.before_save(before, tuple(a[1] for a in obs[1]))
                self.assertEqual(inventory(parent), snapshot)
                self.assertEqual(state, ("empty", "ok", "ok", "retake")[i])
                f.save(root, plan, i, yaw, obs)
            expected = inventory(parent)
            checked = []
            _, angles, content = f.audit(root, fit, checked=checked)
            self.assertEqual(angles, [32., 52., 72.])
            self.assertEqual(len(content), 64)
            result = guide.diagnose(checked)
            self.assertEqual(result["stops"][-1],
                             dict(state="retake", reasons=["repeat_pose"], repeat_of=1))
            counts, n = f.totals(parent, fit)
            self.assertEqual((counts[1000], n), (1, 0))
            self.assertEqual(inventory(parent), expected)
            summary = log.getvalue()
            for word in ("第 3 次摆放", "对照第 1 次", "建议重拍 1", "完整 1 套"):
                self.assertIn(word, summary)
            for secret in ("TestR", "963", "291.5", root.name, fit, ".png"):
                self.assertNotIn(secret, summary)
            # Only the disposable test fixture can be damaged.
            (root/"03_pose"/"L_mean8.png").write_bytes(b"damaged")
            evidence = []
            with self.assertRaises(ValueError):
                f.audit(root, fit, checked=evidence)
            self.assertFalse(evidence)
            with patch.object(guide, "report", side_effect=AssertionError):
                counts, n = f.totals(parent, fit)
            self.assertEqual((counts[1000], n), (0, 1))

    def test_no_silent_ok_if_optics_fails(self):
        for n in (1, 3):
            name = "prefix" if n == 1 else "compare"
            with patch.object(guide.pose_check, name, side_effect=ValueError):
                r = guide.diagnose(self.frames[:n+1])
            self.assertEqual(r["state"], "review")
            self.assertEqual(r["stops"][-1]["reasons"], ["unavailable"])

    def test_discard_and_retype_without_saving(self):
        preview = dict(zip(("cam1", "cam2"), self.frames[1]))
        def grab(n, *args):
            return [preview] if n == 1 else list(window(self.frames[1], 21))
        with patch.dict(sys.modules, {"osv8_source": SimpleNamespace(grab=grab)}), \
                patch.object(cv2, "imshow"), patch.object(cv2, "destroyAllWindows"), \
                patch.object(cv2, "getWindowProperty", return_value=1), \
                patch.object(cv2, "waitKey", side_effect=(32, ord("T"))), \
                redirect_stdout(io.StringIO()):
            self.assertIsNone(f.shoot([self.frames[0]]))


if __name__ == "__main__":
    unittest.main()
