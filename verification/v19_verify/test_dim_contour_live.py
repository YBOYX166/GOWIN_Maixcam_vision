"""Faults before the 32-frame diagnostic must not reach its optical test."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import dim_contour_live as live

np = live.np


def make(i):
    return dict(frame_id=i & live.MASK, calib_id=15, flags=17, width=640, height=480,
                cfg_epoch=99, generation=0, rx_epoch=0, crc32=i+1, certificate=dict(tick=i*642512))


class FakeProbe:
    def __init__(self, keys):
        self.eye_keys = keys
        self.guard = object()
        self.lock = SimpleNamespace(engine=SimpleNamespace(nominal=np.zeros((2,8,2)),start=np.ones((8,3))))
        self.scale = 0.
        self.fail = self.dup = -1
        self.count = 0

    def challenge(self, data, row):
        self.count += 1
        if self.count==self.fail:
            raise ValueError("unobserved")
        plane = np.full((6,2), self.scale*self.count)
        identifier = live.measure.identity(row if self.count!=self.dup else make(0))
        return dict(left=plane,right=plane,method="observed_facets",accuracy_verified=False,
                    frame=identifier,measured=(8,9),lines=4)


class TestIntake(unittest.TestCase):
    def setUp(self):
        self.rows = [make(i) for i in range(live.N)]
        self.keys = [(i,i+100) for i in range(live.N)]
        self.frames = [np.frombuffer(bytes([i]),np.uint8) for i in range(live.N)]
        def verify(geom, rows):
            ids = [r["frame_id"] for r in rows]
            return [self.frames[i] for i in ids], [self.keys[i] for i in ids]
        m = patch.object(live.acquire,"verified", verify)
        m.start()
        self.addCleanup(m.stop)
        self.probe = FakeProbe(tuple(self.keys[:8]))
        self.solid = None
        self.null = False
        self.calls = 0

    def trial(self):
        def anchor(geom,rows,rays,**opts):
            self.assertEqual(rows, self.rows[:8])
            self.assertTrue(opts["temporal_guard"])
            self.assertEqual(opts["refinement"], "refine")
            if not self.null:
                opts["facet_slot"].append(self.probe)
            return self.solid, "none", .5
        def read(frames, cam, points):
            self.assertEqual(len(frames),32)
            self.assertEqual(self.probe.count, 24)
            self.assertFalse(points.flags.writeable)
            self.calls+=1
            return dict(schema="dim-contour-1",diagnostic_only=True,
                        edges={"2-3":dict(status="supported_line"),"4-5":dict(status="photometric_only")})
        with patch.object(live.acquire,"initialize",anchor), patch.object(live.measure,"planes"), \
             patch.object(live.measure,"camera"):
            out = live.window(None,None,self.rows,read)
        return out

    def test_good(self):
        result = self.trial()
        self.assertEqual(result["status"],"static")
        self.assertEqual(self.calls,1)
        ag = live.summary([result,dict(status="no_nomination")])
        self.assertEqual((ag["both"],ag["total"]),(0,2))
        result["observation"]["4-5"]["status"]="supported_line"
        self.assertEqual(live.summary([result])["both"],1)

    def test_motion(self):
        self.probe.fail=24
        self.assertEqual(self.trial()["status"],"motion_or_coverage")
        self.assertEqual(self.calls,0)

    def test_step_by_step_drift(self):
        self.probe.scale=.05
        self.assertEqual(self.trial()["status"],"unsteady_projection")
        self.assertEqual(self.calls,0)

    def test_guard_required(self):
        self.probe.guard=None
        with self.assertRaisesRegex(ValueError,"missing_protected"):
            self.trial()

    def test_metric_never_read(self):
        self.solid=object()
        self.assertEqual(self.trial()["status"],"metric_withheld")
        self.assertEqual(self.calls,0)

    def test_no_nomination(self):
        self.null=True
        self.assertEqual(self.trial()["status"],"no_nomination")
        self.assertEqual(self.calls,0)

    def test_old_face(self):
        self.probe.dup=4
        with self.assertRaisesRegex(ValueError,"stale"):
            self.trial()

    def test_both_eyes_across_chunks(self):
        for side in (0,1):
            tmp=list(self.keys[24])
            tmp[side]=self.keys[7][side]
            before=self.keys[24]
            self.keys[24]=tuple(tmp)
            with self.assertRaisesRegex(ValueError,"repeated_eye"):
                self.trial()
            self.keys[24]=before

    def test_replay(self):
        self.rows[31]["crc32"]=self.rows[0]["crc32"]
        with self.assertRaisesRegex(ValueError,"repeated_packet"):
            self.trial()

    def test_all_boundaries(self):
        for field in (*live.PROFILE,"frame_id"):
            with self.subTest(field=field):
                self.rows[8][field]+=1
                with self.assertRaisesRegex(ValueError,"not_contiguous"):
                    self.trial()
                self.rows[8][field]-=1
        self.rows[16]["certificate"]["tick"]+=100000
        with self.assertRaisesRegex(ValueError,"not_contiguous"):
            self.trial()

    def test_unarmed_and_gap(self):
        tap = live.Capture()
        tap.view=SimpleNamespace(epoch=42)
        tap(make(2))
        tap.arm()
        for i in [0,1]+list(range(3,35)):
            tap(make(i))
        tap(make(35))
        taken=tap.take()
        self.assertEqual((tap.breaks, taken[0]["frame_id"], taken[-1]["frame_id"]), (1,3,34))
        with self.assertRaises(ValueError):
            tap.take()

    def test_wrap(self):
        self.assertTrue(live.continues(make(live.MASK),make(live.MASK+1)))
        a,b=make(0),make(1)
        a["certificate"]["tick"]=(1<<64)-10
        b["certificate"]["tick"]-=10
        self.assertTrue(live.continues(a,b))


if __name__=="__main__":
    unittest.main()
