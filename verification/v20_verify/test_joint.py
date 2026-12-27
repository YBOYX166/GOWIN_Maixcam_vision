"""Per-frame confirmation, competing path and non-inheritance checks."""
from dataclasses import replace
import unittest

import test_turns as fixtures
from fixture import TEST, np
from geometry_v11 import measure
from geometry_v11.optics.projective import Pose
from geometry_v11.v20 import association, joint_turns, link


def changed(source,cam,delta):
    pose=Pose.read(source["corners"],cam)
    delta=np.asarray(delta)
    new=Pose(pose.center,pose.axes,pose.side+delta,pose.cam)
    r=measure.geometry(new.side[[1,2,0]],new.points(),cam)
    return dict(r,method="facets")


class Joint(unittest.TestCase):
    arm=fixtures.TestTurn.arm
    advance=fixtures.TestTurn.advance
    release=fixtures.TestTurn.release

    def setUp(self):
        self.cam=fixtures.sim.camera("hd_crop")
        self.position=1
        self.station=link.Station(TEST,self.cam,calibrated_id=TEST.calib_id,solver="joint")
        self.addCleanup(self.station.close)
        self.station.accept(fixtures.observation(1))

    def witness(self,seq=(True,True,True)):
        r=self.station.result
        other=changed(r.box,self.cam,[.5,.4,1.])
        supported=iter(seq)
        a=joint_turns.Candidate("primary",r.box,r.probe)
        b=joint_turns.Candidate("independent",other,lambda *_:dict(ok=next(supported)))
        self.station.result=replace(r,options=(a,b))

    def test_corroboration(self):
        self.arm()
        for i,yaw in enumerate((16,40,65)):
            self.release(yaw)
            self.witness((True,i!=1,True))
            report=self.advance(3)
        self.assertEqual(report["phase"],"complete")
        self.assertEqual([len(s) for s in report["supported_hypotheses"]],[2,1,2])
        r=report["joint"]
        self.assertEqual(r["valid_paths"],4)
        self.assertTrue(r["diagnostic_only"])
        self.assertFalse(r["accuracy_verified"])
        self.assertNotIn("xyz",r)
        np.testing.assert_allclose(r["dims"],fixtures.sim.DIMS["pilot"],atol=.0001)

    def test_conflict_is_not_a_vote(self):
        cases=[]
        for yaw in (16,40,65):
            self.release(yaw)
            box=self.station.result.box
            cases.append(dict(first=box,second=changed(box,self.cam,[0,45,0])))
        with self.assertRaisesRegex(ValueError,"different_credible_shapes"):
            association.resolve(cases,self.cam,confirmed=True,fixed=False)
        with self.assertRaisesRegex(ValueError,"confirm_same_object"):
            association.resolve(cases,self.cam,confirmed=False,fixed=False)

    def test_loss_erases_all_paths(self):
        self.arm()
        self.release(15)
        self.witness()
        self.assertEqual(self.advance(3)["total"],1)
        self.release(40)
        self.witness()
        self.advance(2)
        self.position+=1
        self.assertEqual(self.advance(1)["total"],0)
        self.assertIsNone(self.station.guide)

    def test_ineligible_acquisition(self):
        self.arm()
        self.release(15)
        self.assertEqual(self.advance(1)["reason"],"missing_confirmed_anchor")
        self.assertIsNone(self.station.guide)


if __name__=="__main__":
    unittest.main()
