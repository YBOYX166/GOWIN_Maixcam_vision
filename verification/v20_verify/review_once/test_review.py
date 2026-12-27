"""Fail early for bad receipts, but keep all three measured veto records."""
from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest import main, TestCase
from unittest.mock import Mock, patch
from weakref import ref as weak

sys.path.insert(0,str(Path(__file__).resolve().parents[3]/"software/host_pc"))
import numpy as np
from geometry_v11.v20 import review_once as new

ref = new.ref


def plane(good=True, roof=False):
    return dict(ok=good,reason="ok" if good else "q6_plane_conflict",
                supported=[1,2] if good or roof else [1],
                faces=[dict(face=0 if roof else 1,conflict=not good)])


class Checks(TestCase):
    def test_controls(self):
        for missing,roof,case in ((False, False, "both_walls_required"),
                                  (True, False, "full_q6_plane_conflict"),
                                  (False, True, "original_conflict")):
            old = Mock(side_effect=[plane(False,roof),plane(),plane()])
            scope = Mock(side_effect=[plane(not missing),plane(),plane()])
            with patch.object(ref.hd_probe,"prepare_q6",return_value=old), \
                 patch.object(ref.upright.window,"support",return_value=(scope,{0:30})), \
                 patch.object(ref.solid_evidence,"outside",side_effect=[None,None,ValueError("bad_edge")]):
                r = new.one({}, {}, [(None,None)]*3)
            self.assertFalse(r["strict"])
            self.assertEqual(r["reason"],case)
            self.assertIsNone(r["original"])
            self.assertEqual(r["frames"][2]["border"],"bad_edge")
            self.assertEqual(scope.call_count,3)
            self.assertEqual(old.call_count,3)

    def test_roof_does_not_become_a_pass(self):
        old = Mock(return_value=plane(False,True))
        with patch.object(ref.hd_probe,"prepare_q6",return_value=old), \
             patch.object(ref.upright.window,"support",return_value=(Mock(return_value=plane()),{0:0})), \
             patch.object(ref.solid_evidence,"outside",return_value=None):
            r = new.one({}, {}, [(None,None)]*3)
        self.assertFalse(r["strict"])
        self.assertFalse(r["original"]["legacy_ok"])
        self.assertEqual(r["reason"],"historical_veto")

    def test_contract(self):
        sample = (np.ones(ref.hd_probe.HD,dtype=np.uint16),
                  np.full(ref.hd_probe.HD,2,dtype=np.uint8))
        repeated = [[sample]*3 for _ in range(3)]
        plan = SimpleNamespace(unpack=lambda:{})
        with self.assertRaisesRegex(ValueError, "three_live_sequences_required"):
            new.review(plan,repeated,independent=False)
        with self.assertRaisesRegex(ValueError, "repeated_live"):
            new.review(plan,repeated,independent=True)
        repeated[0][0] = deepcopy(sample)
        repeated[0][0][1][0,0] |= 4
        with self.assertRaisesRegex(ValueError, "live_q6_flags_only"):
            new.review(plan,repeated,independent=True)

    def test_view_requires_immutable_originals(self):
        q = np.frombuffer(bytes(2*1280*720),np.uint16).reshape(ref.hd_probe.HD)
        flags = np.frombuffer(bytes(1280*720),np.uint8).reshape(ref.hd_probe.HD)
        data = [dict(disp_q=q.view(),conf=flags.view()) for _ in range(3)]
        record = new.Original(None,{"fx":1120},data)
        self.assertTrue(record.match(None,{"fx":1120},data))
        self.assertFalse(record.match(None,{"fx":1121},data))
        self.assertFalse(record.match({},{"fx":1120},data))
        self.assertFalse(record.match(None,{"fx":1120},data[::-1]))
        copied = record.proof()
        copied["strict"] = True
        self.assertFalse(record.proof()["strict"])
        data[1] = dict(data[1],disp_q=data[1]["disp_q"].view())
        self.assertFalse(record.match(None,{"fx":1120},data))
        w = flags.copy()
        w.flags.writeable = False
        data[-1] = dict(data[-1],conf=w)
        self.assertFalse(new.Original(None,{},data).match(None,{},data))

    def test_snapshot_does_not_keep_720p_storage_alive(self):
        def allocate(kind):
            size = np.prod(ref.hd_probe.HD)*np.dtype(kind).itemsize
            return np.frombuffer(bytes(size),kind).reshape(ref.hd_probe.HD)
        data = [dict(disp_q=allocate(np.uint16),conf=allocate(np.uint8))
                for _ in range(3)]
        views = [weak(a) for f in data for a in f.values()]
        record = new.Original(None, {}, data)
        self.assertTrue(record.match(None, {}, data))
        data.clear()
        self.assertTrue(all(p() is None for p in views))
        self.assertEqual(record.proof()["reason"], "missing")


if __name__=="__main__":
    main()
