"""Synthetic audit surfaces. The diagnostic must never rescue a measurement."""
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import patch

import front_evidence_study as study

np = study.np


class Admission(TestCase):
    def test_no_rewritten_result(self):
        state = dict(requests=[])
        marker = object()
        def call(*args, **kwargs):
            study.panel.field_edges.peak_list(np.array([0.,0.,1.,0.,0.]),np.arange(5.),
                                              np.ones(5,bool),1.,1)
            return marker
        before = study.panel.scan
        with patch.object(study.panel, "scan", call):
            with study.observe(state):
                self.assertIs(study.panel.scan(*([None]*6+[1,-1,12.])), marker)
        self.assertIs(study.panel.scan,before)
        self.assertEqual(len(state["requests"]),1)
        self.assertAlmostEqual(state["requests"][0][1][0][0],2.)

    def test_no_replacement_on_refusal(self):
        def veto(*args, **kwargs):
            raise ValueError("ambiguous_border")
        before = study.panel.field_edges.peak_list
        with patch.object(study.panel, "scan", veto):
            with self.assertRaisesRegex(ValueError,"ambiguous_border"), study.observe(dict(requests=[])):
                study.panel.scan(*([None]*6+[1,-1,12.]))
        self.assertIs(study.panel.field_edges.peak_list, before)

    def test_depth_sign_and_mask(self):
        x = np.tile(np.arange(4),(15,1))
        y = np.zeros_like(x)
        xy = np.stack([x,y],axis=2)
        eye = np.tile([20.,30.,10.,5.], (15,1))
        q = np.array([[640,640,640,512]],"u2")
        good = np.ones_like(q,bool)
        expect = np.full(x.shape,10.)
        def go():
            return study.statistics([eye,eye],q,good,xy,expect,1)
        a = go()
        self.assertEqual((a["polarity"],a["paired"],a["in"]["near"],a["out"]["behind"]),(-1,1.,1.,1.))
        q[0,-1] = 736
        self.assertEqual(go()["out"]["ahead"],1.)
        good[0,-1] = False
        self.assertEqual(go()["out"]["ahead"],0.)

    def test_split_halves_are_genuine(self):
        cam = dict(fx=600.,fy=600.,cx=320.,cy=240.,d_cx=0.,baseline_mm=30.)
        surface = SimpleNamespace(center=np.array([0.,0.,600.]),scale=1.,distance=600.,
                                  basis=np.eye(3,2),normal=np.array([0.,0.,1.]))
        ev = SimpleNamespace(pairs=np.ones((3,480,640), bool),
                             med=np.full((3,480,640),1920,"u2"))
        ev.pairs[1,:,:] = False
        rows = np.zeros((2,480,640),"f")
        rows[1,240:,:] = 128.
        args = None,cam,surface,np.eye(2),[-65.,-25.],[65.,25.],1,1,12.
        a,b = study.flank_evidence(ev,[rows,rows],args,0.)["halves"]
        self.assertEqual((a["paired"],b["paired"]),(0.,1.))
        self.assertEqual((a["out"]["occupied"],b["out"]["near"]),(0.,1.))
        self.assertIn("censored",study.flank_evidence(ev,[rows,rows],args,245.))


if __name__ == "__main__":
    main()
