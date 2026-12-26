"""Synthetic anchor selection and open-patch refusal tests. No images saved."""
from types import SimpleNamespace
import unittest

import probe_replay as study
from dev_roll import np
from test_flank import LowView,generate,Receiver,sample,grid
from geometry_v11.v19 import probe_strata as selector
from geometry_v11.optics import native
from geometry_v11.joint import current
from geometry_v11.quality.scoped_motion import Rays
from udp_contest_v9 import DTYPE


def inputs(n):
    random=np.random.default_rng(437)
    flat=np.sort(random.choice(640*480,n+150,replace=False))
    y,x=np.divmod(flat,640)
    take=np.sort(random.choice(n+150,n,replace=False))
    return x,y,take


def evidence():
    return SimpleNamespace(med=np.zeros((3,480,640),dtype="u2"),
                           pool=np.zeros((3,480,640),dtype="u1"),
                           pairs=np.ones((3,480,640),dtype=bool))


class Strips(unittest.TestCase):
    def test_sizes_and_coverage(self):
        for n in (12,600,601,625,1199,1200,1235,19913,240000):
            x,y,take=inputs(n)
            ev=evidence()
            spatial,group=selector.strata(x[take],y[take],min(600,n))
            through=take[spatial]
            for policy in study.METHODS[1:]:
                ids=selector.choose(x,y,take,ev,policy=policy)
                self.assertEqual(len(ids),min(600,n))
                self.assertTrue(np.all(ids[1:]>ids[:-1]))
                quota={"quota":10,"blocks":20,"axis":10}.get(policy,1) if 600<n<=2400 else 1
                chosen=np.bincount(group[np.isin(through,ids)]//quota,minlength=min(600,n)//quota)
                self.assertTrue(np.all(chosen==quota))
                self.assertTrue(np.array_equal(ids,selector.choose(x,y,take,ev,policy=policy)))

    def test_ignores_absolute_code_and_challenge(self):
        x,y,take=inputs(2501)
        ev=evidence()
        for i in (1,2):
            ev.med[i,y,x]=np.arange(len(x))%100*(2+i)
            ev.pool[i,y,x]=np.arange(len(x))%5
        for policy in study.METHODS[1:]:
            ids=selector.choose(x,y,take,ev,policy=policy)
            ev.med+=400
            ev.med[0]=np.arange(640,dtype="u2")
            self.assertTrue(np.array_equal(ids,selector.choose(x,y,take,ev,policy=policy)))

    def test_curvature_cancels_affine_disparity_in_both_halves(self):
        ev=evidence()
        yy,xx=np.indices(ev.med.shape[1:])
        ev.med[1]=300+xx+2*yy
        ev.med[2]=600+2*xx+yy
        x=np.array([8,300,580,638,0]); y=np.array([12,240,419,0,479])
        score=selector.bending(x,y,ev)
        self.assertTrue(np.all(score[:3]==0))
        self.assertTrue(np.all(score[3:]>10000))
        ev.med[1:,240,300]+=40
        self.assertEqual(selector.bending(x,y,ev)[1],40)
        ev.pairs[2]=False
        self.assertTrue(np.all(selector.bending(x,y,ev)>10000))

    def test_oblique_footprint_has_no_axis_penalty(self):
        ev=evidence()
        yy,xx=np.indices(ev.med.shape[1:])
        ev.med[1]=ev.med[2]=103+xx*3+yy
        x=np.arange(64,245)
        y=np.full_like(x,210)
        for a,b in ((x,y),(y,x)):
            self.assertFalse(selector.longest(a,b,ev).any())
            ev.med[1:,b[45],a[45]]+=27
            self.assertEqual(selector.longest(a,b,ev)[45],27)
            ev.med[1:,b[45],a[45]]-=27

    def test_both_halves_required_for_preference(self):
        x,y,take=inputs(1200)
        order,_=selector.strata(x[take],y[take],600)
        reject,prefer=take[order[::2]],take[order[1::2]]
        ev=evidence()
        ev.pairs[1,y[reject],x[reject]]=False
        ev.pool[1:,y[reject],x[reject]]=4
        ev.med[1,y[prefer],x[prefer]]=130
        for mode in ("halves","repeat"):
            self.assertTrue(np.array_equal(selector.choose(x,y,take,ev,policy=mode),np.sort(prefer)))

    def test_paired_experiment_does_not_convert_refusals(self):
        bad=dict(reject="late",passed=0,decisions={})
        out=study.summarize([dict(refused="broad_motion"),dict.fromkeys(study.METHODS,bad)])
        for result in out.values():
            self.assertEqual(result["visible"],0)
            self.assertEqual(result["eligible_later"],32)
            self.assertEqual(result["refusals"],dict(late=1))


class Refit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not native.connect():
            raise RuntimeError("native optics missing")
        cls.scene=LowView(yaw=30.,roll=4.)
        cls.raw=generate(cls.scene)
        cls.rays=Rays(grid())
        cls.a=study.open_anchor(cls.raw,cls.scene.cam,cls.rays)

    def test_no_outside_or_duplicated_probes(self):
        zones,ev,chart,box,old=self.a
        for bad in [lambda x,y,t: t[:8],lambda x,y,t: np.full(min(600,len(t)),t[0]),
                    lambda x,y,t: np.arange(min(600,len(t)))+len(x)]:
            with self.assertRaisesRegex(ValueError,"invalid_probe_address"):
                current.Patches(chart,old.start,*ev.observed,"facets",sampler=bad)
        with self.assertRaisesRegex(ValueError,"open_preview_only"):
            current.Patches(chart,old.start,*ev.observed,"walls",sampler=lambda x,y,t:t)

    def test_native_footprints_and_current_refusals(self):
        zones,ev,chart,box,old=self.a
        corners=old.start
        for mode in study.METHODS[1:]:
            seen=[]
            def choose(x,y,t):
                seen.append(len(t))
                return selector.choose(x,y,t,ev,policy=mode)
            p=current.Patches(chart,corners,*ev.observed,"facets",sampler=choose)
            self.assertEqual(len(p.ids),len(old.patch.ids))
            self.assertEqual(p.supported,old.patch.supported)
            self.assertTrue(np.all(ev.observed[1][p.y,p.x]))
            self.assertTrue(np.array_equal(p.reference,ev.observed[0][p.y,p.x].astype(float)/64.))
            self.assertGreater(max(seen),600)
            raw=self.raw[-1]
            p.measure(raw["disp_q"],raw["conf"])
            for group in p.by_face:
                q=raw["disp_q"].copy()
                c=raw["conf"].copy()
                c[p.y[group],p.x[group]]=0
                if len(p.by_face)==2:
                    with self.assertRaisesRegex(ValueError,"lost_second_surface"):
                        p.measure(q,c)
            with self.assertRaisesRegex(ValueError,"lost_second_surface"):
                p.measure(raw["disp_q"],np.zeros_like(raw["conf"]))

    def test_future_frames_cannot_change_the_anchor(self):
        payload=self.scene.render()
        source=Receiver(self.scene.cam,42)
        rows=[source.emit(sample(payload,k),k)[0][-1] for k in range(8,13)]
        for name in study.METHODS[1:]:
            clean=study.evaluate(name,self.a,self.raw,rows,self.scene.cam,self.rays)
            self.assertGreater(clean["passed"],0)
            hidden=[]
            for row in rows:
                b=np.frombuffer(row["raw"],DTYPE).copy()
                b["conf"][:]=0
                masked=dict(row)
                masked["conf"]=b["conf"].reshape(480,640)
                hidden.append(masked)
            denied=study.evaluate(name,self.a,self.raw,hidden,self.scene.cam,self.rays)
            self.assertEqual(denied["passed"],0)
            self.assertEqual(denied["candidates"],clean["candidates"])


if __name__=="__main__":
    unittest.main()
