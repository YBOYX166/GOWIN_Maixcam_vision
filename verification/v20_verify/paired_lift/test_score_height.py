"""Small, synthetic contract checks. No experiment files, renders, or labels."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
import json
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_height as score

p, c = score.predict, score.c
KEYS = [(k, i) for k in c.SOURCES for i in range(len(c.slots(k)) // 4)]
# Count passing frames per stop. These are artificial bit patterns, not results.
A = [(3, 3, 3), (3, 3, 0), (3, 3, 0), (3, 3, 1), (3, 1, 1)]
B = [(3, 3, 3)] * 3 + [(3, 3, 0)] * 2


def check(n):
    return dict(strict=n == 3, frames=[
        dict(old="ok", full="ok" if j < n else "roof", border="ok",
             conflict=[] if j < n else [0]) for j in range(3)])


def table(pattern):
    out = {}
    positive = iter(pattern)
    for key, i in KEYS:
        same = i != 2
        result = dict(same=same, limit_pct=2, false_empty=False, empty_confirmed=False,
                      wrong_merge=False)
        row = dict(suite=key, index=i, cam={"f": 1}, slots=list(c.slots(key)),
                   frozen="{}", digest=sha256(b"{}").hexdigest())
        if same:
            stops = next(positive)
            result.update(linked=dict(axes=True, five=True, live=min(stops) == 3, worst=[1]*5),
                          initial=dict(live=False))
            detail = dict(vetoes=["identity"], independent=[check(0) for _ in stops],
                          checks=dict(linked=[check(n) for n in stops]))
            row["decision"] = dict(accepted=False, detail=detail)
        out[f"{key}_{i}"] = row, result
    return out


class Pairing(unittest.TestCase):
    def test_paired_changes_at_exact_gate_are_never_metric_authority(self):
        b = dict(reversed(list(table(B).items())))
        report = score.pair(table(A), b)
        self.assertEqual(report["paired"]["frames"], dict(n=45, gain=8, lost=2, kept=31))
        self.assertEqual(report["paired"]["stops"]["n"], 15)
        self.assertEqual(report["paired"]["live_groups"]["n"], 5)
        self.assertTrue(report["optical_goals"])
        self.assertFalse(report["metric_authorized"])
        self.assertEqual(report["raised"]["five_and_accepted"], 0)
        self.assertEqual(report["raised"]["vetoes"], {"identity": 5})

    def test_missing_candidates_stay_in_denominator(self):
        b = table(B)
        row, result = b["shift_walk_0"]
        result["linked"].update(worst=None, live=False, five=False, axes=False)
        detail = row["decision"]["detail"]
        detail["checks"]["linked"] = []
        detail["independent"] = [dict(frames=[]) for _ in range(3)]
        report = score.pair(table(A), b)
        summary = report["raised"]
        self.assertEqual((summary["frames"], summary["stops"]), (30, 10))
        self.assertEqual(summary["conflicts"]["no_candidate"], 9)
        self.assertEqual(report["paired"]["initial_frames"]["n"], 45)
        self.assertIsNone(summary["worst"])
        self.assertFalse(report["optical_goals"])

    def test_each_optical_gate_can_stop_promotion(self):
        for field in ("false_empty", "empty_confirmed", "wrong_merge", "five", "frame", "groups"):
            with self.subTest(field=field):
                # The groups case holds 39 successful frames but only two complete triples.
                pattern = B if field != "groups" else [(3, 3, 3)]*2 + [(3, 2, 2)]*3
                b = table(pattern)
                if field == "frame":
                    pts = b["material_ready_1"][0]["decision"]["detail"]["checks"]["linked"]
                    pts[0] = check(2)
                elif field == "five":
                    b["shift_walk_0"][1]["linked"]["five"] = False
                elif field != "groups":
                    b["material_mid_2"][1][field] = True
                self.assertFalse(score.pair(table(A), b)["optical_goals"])

    def test_bad_counts_and_unpaired_swaps(self):
        b = table(B)
        b.pop("material_ready_2")
        with self.assertRaisesRegex(RuntimeError, "wrong_denominator"):
            score.outcomes(b)
        for err in ("wrong_stop_count", "wrong_frame_count"):
            b = table(B)
            checks = b["shift_walk_0"][0]["decision"]["detail"]["checks"]["linked"]
            (checks if err == "wrong_stop_count" else checks[0]["frames"]).pop()
            with self.assertRaisesRegex(RuntimeError, err):
                score.outcomes(b)
        for field in ("label", "same", "limit_pct"):
            b = table(B)
            if field == "label":
                b["other"] = b.pop("material_mid_2")
            elif field == "same":
                b["material_mid_2"], b["material_mid_1"] = b["material_mid_1"], b["material_mid_2"]
            else:
                b["shift_walk_0"][1][field] = 3
            with self.assertRaisesRegex(RuntimeError, "unpaired"):
                score.pair(table(A), b)
        with self.assertRaisesRegex(RuntimeError, "baseline_drift"):
            score.pair(table(B), table(A))

    def test_records_require_same_camera_and_distinct_inputs(self):
        a, b = table(A), table(B)
        rows = {(k, i): b[f"{k}_{i}"][0] for k, i in KEYS}
        for row in rows.values():
            row["slots"] = [100+i for i in row["slots"]]
        generator = SimpleNamespace(design=lambda *_: (), header=lambda *_: "header")
        assessor = SimpleNamespace(evaluate=lambda r, *_: b[f"{r['suite']}_{r['index']}"][1])
        with patch.dict(sys.modules, generate=generator, assess=assessor), \
                patch.object(c, "profile", return_value=(None, None)), \
                patch.object(c, "check_start", return_value="header"):
            self.assertEqual(set(score.records("00", rows, a)), set(a))
            for field, value in (("cam", {"f": 2}), ("slots", [100, 101, 2, 103])):
                with patch.dict(rows["shift_walk", 0], {field: value}), \
                        self.assertRaisesRegex(RuntimeError, "unpaired"):
                    score.records("00", rows, a)


class Replay(unittest.TestCase):
    def setUp(self):
        self.args = "00", "material_mid", "fixture"
        self.cam = {"f": 1}
        self.items = []
        for i in c.slots(self.args[1]):
            tail = [dict(disp_q=c.np.array([[i*3+j]], dtype="uint16"),
                         conf=c.np.array([[255]], dtype="uint8")) for j in range(3)]
            self.items.append((i, [i]*8 + tail, self.cam, f"tag{i}"))

        def prepare(frames, cam):
            self.assertEqual(frames, [frames[0]]*8)
            self.assertEqual(cam, self.cam)
            return SimpleNamespace(describe=lambda: dict(proposal=frames[0]))

        def freeze(visits, **kwargs):
            self.assertEqual(len(visits), 3)
            self.assertEqual(kwargs, dict(confirmed=True, same_support=True, ablate=True))
            raw = json.dumps(dict(cam=self.cam, first=visits[0].describe())).encode()
            return p.work.Plan(raw, sha256(raw).hexdigest())

        def held(tail):
            self.assertEqual(len(tail), 3)
            self.assertTrue(all(int(conf[0, 0]) == p.wire.CONF_LIVE for _, conf in tail))
            return [int(q[0, 0]) for q, _ in tail]

        def review(plan, views, *, independent):
            self.assertTrue(independent)
            return dict(detail=dict(frozen=plan.digest), values=[held(v) for v in views],
                        accuracy_verified=False, identity_verified=False, metric_authorized=False)

        stream = patch.object(c, "stream", side_effect=lambda *_: iter(self.items))
        self.addCleanup(stream.stop)
        stream.start()
        for name, fn in dict(prepare=prepare, freeze=freeze, review=review,
                             _fields=lambda tail, n: held(tail),
                             _one=lambda prop, cam, v: dict(empty=prop, values=v)).items():
            stub = patch.object(p.work, name, fn)
            self.addCleanup(stub.stop)
            stub.start()
        self.rows = p.static(*self.args)
        p.independent(*self.args, self.rows)

    def replay(self):
        p.independent(*self.args, self.rows, review=True)

    def test_disjoint_views_and_empty_control(self):
        self.replay()
        self.assertEqual(self.rows[0]["decision"]["values"], [[0,1,2], [3,4,5], [6,7,8]])
        self.assertEqual(self.rows[2]["empty_check"], dict(empty=11, values=[33,34,35]))
        with self.assertRaisesRegex(RuntimeError, "duplicate_decision"):
            p.independent(*self.args, self.rows)
        for slot in (1, 11):
            with patch.dict(self.items[slot][1][-1], disp_q=c.np.array([[999]])), \
                    self.assertRaisesRegex(RuntimeError, "replay_mismatch"):
                self.replay()

    def test_sequence_receipt_and_missing_group(self):
        original = self.items.copy()
        for seq, reason in (([original[1], original[0], *original[2:]], "live_source"),
                            (original[:-1], "missing_group"), (original + [original[0]], "live_source")):
            self.items = seq
            with self.assertRaisesRegex(RuntimeError, reason):
                self.replay()
        self.items = original
        slots = list(self.rows[1]["slots"])
        slots[0] = "substituted_outside_quartet"
        for field, value, reason in (("slots", slots, "wrong_group_binding"),
                                     ("source", "different", "live_source"),
                                     ("index", 2, "live_source")):
            with patch.dict(self.rows[1], {field: value}), self.assertRaisesRegex(RuntimeError, reason):
                self.replay()
        self.rows.pop()
        with self.assertRaisesRegex(RuntimeError, "wrong_group_binding"):
            self.replay()

    def test_short_tail_duplicate_static_or_truncated_control(self):
        original = self.items.copy()
        self.items[1] = (*original[1][:3], original[0][3])
        with self.assertRaisesRegex(RuntimeError, "wrong_static_binding"):
            p.static(*self.args)
        self.items = original[:-1]
        with self.assertRaisesRegex(RuntimeError, "lost_static"):
            p.static(*self.args)
        self.items = original
        self.items[3][1].pop()
        with self.assertRaisesRegex(RuntimeError, "live_source"):
            self.replay()

    def test_frozen_plan_and_false_authority(self):
        with patch.dict(self.rows[0], frozen="{}"), self.assertRaisesRegex(ValueError, "changed_plan"):
            self.replay()
        for field in ("accuracy_verified", "identity_verified", "metric_authorized"):
            bad = deepcopy(self.rows[0]["decision"])
            bad[field] = True
            with patch.object(p.work, "review", return_value=bad), \
                    self.assertRaisesRegex(RuntimeError, "diagnostic_only"):
                self.replay()


class Isolation(unittest.TestCase):
    def test_no_generation_or_grade_imports_in_prediction(self):
        isolated = SimpleNamespace(modules={})
        with patch.object(p, "sys", isolated), patch.object(p.base, "sys", isolated), \
                patch.object(p, "original") as original:
            p.ungraded()
            for name in ("assess", "generate", "lift", "score_height", "shift_grade", "material_grade"):
                with patch.dict(isolated.modules, {"test."+name: object()}), \
                        self.assertRaisesRegex(RuntimeError, "prediction_only"):
                    p.ungraded()
            original.assert_called_once()

    def test_sealed_controls_require_all_seven_matching_rows(self):
        rows = table(A)
        archive = {k+".json": dict(r, source=c.SOURCES[r["suite"]]) for k, (r, _) in rows.items()}
        index = dict(suites=c.SOURCES, trials=[(k, "row") for k in archive])
        diag = dict(input=c.A_TRIAL, results={k: v for k, (_, v) in rows.items()})
        archive.update({"manifest.json": index, "diagnostics.json": diag})
        with patch.object(p, "original"), patch.object(score.io, "where", return_value=Path("memory")), \
                patch.object(score, "read", side_effect=lambda path: archive[path.name]), \
                patch.object(score, "digest", side_effect=lambda path: (
                    c.A_RESULT if path.name == "diagnostics.json" else "row")):
            self.assertEqual(set(score.original_rows()), set(rows))
            for obj, field, value, reason in (
                (diag, "input", "decoy", "wrong_original"),
                (index, "trials", index["trials"][:-1], "incomplete_original"),
                (archive["shift_walk_0.json"], "index", 1, "wrong_control"),
                (archive["shift_walk_0.json"], "source", "decoy", "wrong_control"),
            ):
                with patch.dict(obj, {field: value}), self.assertRaisesRegex(RuntimeError, reason):
                    score.original_rows()

    def test_cannot_swap_catalogue_or_prediction_file(self):
        root = Path("memory")
        with patch.object(c, "folder", return_value=root), patch.object(c, "digest", return_value="old"), \
                patch.object(c, "read", side_effect=AssertionError("opened unauthenticated record")), \
                self.assertRaisesRegex(RuntimeError, "changed_receipt"):
            next(c.stream("00", "shift_walk", "new"))
        with patch.object(c, "folder", return_value=root), patch.object(p, "digest", return_value="s"), \
                patch.object(c, "catalogue", return_value={"receipts": {"suite": "a"}}), \
                patch.object(p, "read", return_value={"receipts": {"suite": "b"}}), \
                self.assertRaisesRegex(RuntimeError, "bad_catalogue"):
            p.index("00", "s")
        files = {f"{k}_{i}.json": "s" for k, i in KEYS}
        meta = dict(**c.SCOPE, versions={}, code="00", controls=c.A_TRIAL,
                    files=files, catalogue="cat")
        with patch.object(c, "folder", return_value=root), patch.object(p, "sources", return_value={}), \
                patch.object(score, "read", return_value=meta), patch.object(score, "digest", return_value="s"), \
                patch.object(p, "index", return_value=c.SOURCES), patch.object(p, "independent") as replay:
            with self.assertRaisesRegex(RuntimeError, "prediction_digest"):
                score.verified("00", "forged")
            with patch.dict(files):
                files["decoy.json"] = files.pop("shift_walk_0.json")
                with self.assertRaisesRegex(RuntimeError, "prediction_scope"):
                    score.verified("00", "s")
            files["shift_walk_0.json"] = "changed"
            with self.assertRaisesRegex(RuntimeError, "changed_outcome"):
                score.verified("00", "s")
            replay.assert_not_called()

    def test_replay_failure_precedes_any_label_access(self):
        folder = MagicMock()
        folder.__truediv__.return_value.exists.return_value = False
        with patch.object(c, "folder", return_value=folder), patch.object(p, "ungraded"), \
                patch.object(p, "sources"), patch.object(score, "verified", side_effect=RuntimeError("replay")), \
                patch.object(score, "original_rows") as controls, patch.object(score, "records") as records, \
                patch.object(score, "write") as write, self.assertRaisesRegex(RuntimeError, "replay"):
            score.score("00", "s")
        for action in (controls, records, write):
            action.assert_not_called()


if __name__ == "__main__":
    unittest.main()
