"""Small synthetic unit checks. No camera, private recipe or motion truth files."""

from itertools import product
import unittest
from unittest.mock import patch
import ledger
from ledger import np
from geometry_v11.v20.auto_pose import Decision
from geometry_v11.v20.auto_pose.timeline import Timeline, LAG, CLOSE, DRAIN
from geometry_v11.v20 import wire
import predict
import judge
import prefix

CAM = dict(
    width=1280, height=720, cx=640.0, cy=360.0, fx=1110.0, fy=1110.0, baseline_mm=31.0, d_cx=0.1
)


def fake(seq, poses):
    take = sum((p == seq for p in poses), 0) > 0
    held = any(p <= seq < p + 110 for p in poses)
    return Decision(
        seq, "request" if take else "held" if held else "no_target", pulse=take, active=held
    )


def script(poses, count):
    tl = Timeline(CAM)
    events = [tl._observe(fake(i + 1, poses)) for i in range(count)]
    return dict(session=tl.snapshot(), timeline=events)


def shape(dx):
    p = np.asarray(list(product([-2.0, 2.0], [-1.0, 1.0], [-3.0, 3.0]))) + np.array([dx, 0, 1300.0])
    return dict(corners=p, dims=[4.0, 2.0, 6.0], volume_cm3=0.048, rig_range_mm=1300.0, xyz=p.mean(0))


class Test(unittest.TestCase):
    def test_prefix_and_fixed_turnaround(self):
        short = script([22], 100)
        long = script([22, 155, 329], 550)
        self.assertEqual(short["timeline"], long["timeline"][:100])
        self.assertTrue(short["session"]["events"][0]["incomplete"])
        for e in long["session"]["events"]:
            self.assertEqual(e["first"], e["issued"] + LAG)
            self.assertEqual(e["seal"], e["first"] + CLOSE)
            self.assertTrue(e["stationary"])
            self.assertFalse(e["incomplete"])

    def test_zero_hold_during_cut(self):
        plan = Timeline(CAM)
        for i in range(1, 21):
            z = plan._observe(
                Decision(
                    i,
                    "candidate" if i == 10 else "request" if i == 2 else "held",
                    active=i != 10,
                    pulse=i == 2,
                )
            )
            if i >= 10:
                self.assertEqual(z[2], 0)
        self.assertFalse(plan.snapshot()["events"][0]["stationary"])
        plan.cut("lost")
        self.assertFalse(plan.available(1000))

    def test_busy_and_overflow(self):
        for times in ([1, 4], [1, 130, 251, 390]):
            with self.assertRaises(ValueError):
                script(times, 400)

    def test_late_model_never_restored(self):
        doc = script([2], 170)
        self.assertEqual(set(k[-1] for k in doc["timeline"][111:]), {0})
        self.assertEqual(doc["session"]["events"][0]["retired"], 112)

    def test_receipt_cannot_revise_prefix(self):
        first = dict(
            initial="f", suite="test", trace=[[1, 12, 4, "ok"]], timeline=[[1, "settling", 0]]
        )
        later = dict(
            first,
            trace=[*first["trace"], [1, 13, 3, "ok"]],
            timeline=[*first["timeline"], [2, "request", 1]],
        )
        self.assertEqual(prefix.prove(first, later), 1)
        for key in ("trace", "timeline"):
            with self.assertRaisesRegex(ValueError, "retrospective_change"):
                prefix.prove(first, dict(later, **{key: list(reversed(later[key]))}))
        with self.assertRaisesRegex(ValueError, "wrong_suite"):
            prefix.prove(first, dict(later, initial="other"))
        with self.assertRaisesRegex(ValueError, "first_frame_or_gap"):
            prefix.sample([(2, None, None, CAM)])

    def test_cut_inside_last_witness(self):
        at = 21
        tl = Timeline(CAM)
        for i in range(1, 155):
            e = fake(i, [at])
            if i == at + LAG + 10:
                e = Decision(i, "uncertain")
            tl._observe(e)
        self.assertEqual(tl.snapshot()["events"][0]["retired"], at + LAG + 10)
        self.assertFalse(tl.snapshot()["events"][0]["stationary"])
        self.assertEqual(tl.latest, 0)

    def test_coverage(self):
        poses = [11, 150, 309]
        scan = script(poses, 550)
        labels = [dict(stop=None, phase="empty") for _ in range(550)]
        for num, seq in enumerate(poses):
            labels[seq - 1 : seq + 102] = [dict(stop=num, phase="still", object=shape(0))] * 103
        summary, _ = judge.windows(scan, labels)
        self.assertTrue(summary["all_three"])
        self.assertEqual(summary["held_in_empty"], 21)
        labels[poses[1] + 7] = dict(stop=None, phase="turn", object=shape(0))
        summary, targets = judge.windows(scan, labels)
        self.assertFalse(summary["all_three"])
        self.assertIsNone(targets[1])
        self.assertEqual(summary["distinct_stops"], 2)

    def test_empty_refusal_is_kept(self):
        self.assertFalse(judge.measure(None, shape(0))["five"])
        self.assertFalse(judge.measure(shape(0), None)["three"])
        self.assertFalse(predict.compute((), CAM)["joint"]["pivot"]["accepted"])
        self.assertEqual(predict.shared(((),), CAM), {"skipped": "incomplete_stops"})

    def test_iou_center_and_corner_score(self):
        box = shape(0)
        same = shape(0)
        same["corners"] = same["corners"][::-1]
        score = judge.measure(box, same)
        self.assertEqual(score["corner_rms_mm"], 0.0)
        self.assertAlmostEqual(score["iou"], 1.0)
        self.assertAlmostEqual(judge.measure(box, shape(2))["iou"], 1.0 / 3.0)
        self.assertAlmostEqual(judge.measure(box, shape(4))["iou"], 0.0)
        self.assertAlmostEqual(judge.measure(box, shape(6))["iou"], 0.0)
        self.assertAlmostEqual(judge.measure(box, shape(2))["center_mm"], 2.0)

    def test_sealed_input(self):
        with self.assertRaisesRegex(ValueError, "no_receipt"):
            ledger.frozen(ledger.ROOT / "README.md", "1" * 64)
        with self.assertRaisesRegex(ValueError, "output_label"):
            ledger.output("../x")

    def test_slots_never_supply_hidden_fields(self):
        seq = script([9], 119)
        frames = []
        codes = []
        for i in range(119):
            a = np.zeros((4, 6), dtype=wire.DTYPE)
            a["raw_left"] = i
            a["raw_right"] = i + 128
            a["conf"] = 255
            codes.append(predict.crc32(a))
            frames.append((i, a, CAM, str(i // 11)))
        with patch.object(predict.mr, "frames", return_value=iter(frames)), patch.object(
            predict, "Track"
        ) as T:
            T.return_value.feed.return_value = dict(chain=0, tracks=0, stereo_links=0, reason="none")
            shots, trace = predict.prepare(
                dict(seq, suite="test", source="fixture"),
                dict(cam=CAM, frame_count=119, native_crc=codes),
            )
        self.assertEqual(len(shots[0]), 11)
        self.assertEqual([int(v["raw_left"][0, 0]) for v in shots[0][:8]], list(range(12, 20)))
        for v in shots[0][8:]:
            self.assertEqual(set(v), {"disp_q", "conf"})
            self.assertEqual(int(v["conf"][0, 0]), 0x92)
            self.assertFalse(v["conf"].flags.writeable)
        self.assertEqual(len(trace["trace"]), 119)


if __name__ == "__main__":
    unittest.main()
