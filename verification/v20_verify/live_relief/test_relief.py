"""Local geometric and turn-lifecycle tests; no sensor or ground truth file."""
from pathlib import Path
from types import SimpleNamespace as NS
import sys
from unittest import TestCase, main

sys.path.insert(0,str(Path(__file__).resolve().parents[3]/"software"/"host_pc"))
from geometry_v11.v20.live_relief import build, np
from geometry_v11.v20.live_relief import temporal


def fixture(flat=False):
    cam = dict(width=1280,height=720,fx=1120.,fy=1118.,cx=640.,cy=360.,
               baseline_mm=30.4,d_cx=.3)
    y,x = np.mgrid[4:720:8,4:1280:8]
    mask = (np.abs(x-640)<190)&(np.abs(y-360)<113)
    z = np.arange(1280)-640
    code = 21.*(1.-(0*z if flat else np.abs(z))/cam["fx"])+cam["d_cx"]
    ideal = np.broadcast_to(code,(720,1280))
    q = np.rint(ideal*64.).astype("u2")
    conf = np.full(q.shape,0x82,dtype="u1")
    rays = np.stack(((x-640.)/1120.,(y-360.)/1118.,np.ones_like(x)),-1)
    return cam, mask, q, conf, ideal, NS(rays=rays,level=rays[:,:,1]*30.)


class Geometry(TestCase):
    def test_one_or_two_walls(self):
        for flat in (False,True):
            c,m,q,t,ideal,_ = fixture(flat)
            rng = np.random.default_rng(58)
            q[4::8,4::8] += rng.integers(-6,7,m.shape,dtype="i2").astype("u2")
            obj = build(c,[0,1,0],m,q,t)
            self.assertEqual(len(obj.groups),1 if flat else 2)
            self.assertLess(np.median(abs(obj.estimated-ideal[obj.y,obj.x])),.012)
            self.assertTrue(np.all(obj.x%8==6) and np.all(obj.y%8==2))
            p = obj.points(q,t)
            self.assertFalse(p["metric_authorized"])
            x,y = p["pixels"].T
            self.assertTrue(p["visible_only"] and np.all(t[y,x]==0x82))
            native = c["fx"]*c["baseline_mm"]/(q[y,x]/64.-c["d_cx"])
            np.testing.assert_allclose(p["native_mm"][:,2],native)

    def test_reject_incomplete_support(self):
        c,m,q,t,_,_ = fixture()
        obj = build(c,[0,1,0],m,q,t)
        t[obj.y[obj.groups[1]],obj.x[obj.groups[1]]] = 0
        with self.assertRaisesRegex(ValueError,"surface_conflict"):
            obj.points(q,t)
        t.fill(0x82)
        with self.assertRaisesRegex(ValueError,"surface_conflict"):
            obj.points(q+64,t)
        with self.assertRaises(ValueError):
            build(c,[1.,0.,0.],m,q,t)
        with self.assertRaises(ValueError):
            build(c,[0.,1.,0.],m,q,np.zeros_like(t))

    def test_no_phantom_points(self):
        c,m,q,t,_,_ = fixture()
        obj = build(c,[0,1,0],m,q,t)
        t[obj.y[::5],obj.x[::5]]=0
        q[obj.y[1::6],obj.x[1::6]]=65535
        p = obj.points(q,t)
        x,y = p["pixels"].T
        self.assertTrue(len(x)>0 and np.all(t[y,x]==0x82) and np.all(q[y,x]<6144))

    def test_median_is_native_and_current_support_is_required(self):
        c,m,q,t,_,_ = fixture()
        surface=build(c,[0.,1.,0.],m,q,t)
        def take(code):
            return temporal.sample(code,t,surface.x,surface.y)
        a,b = take(q+6),take(q-2)
        t[surface.y[::7],surface.x[::7]]=0
        z=take(q+3)
        p=temporal.measured(surface,[a,b],z)
        x,y=p["pixels"].T
        self.assertTrue(np.all(t[y,x]!=0))
        np.testing.assert_array_equal(p["q6"],q[y,x]+3)
        with self.assertRaisesRegex(ValueError,"sparse_patch"):
            temporal.measured(surface,[a,b],take(q+64))

    def test_moving_preview_uses_this_frame_and_only_certified_rays(self):
        from time import perf_counter
        from unittest.mock import Mock
        from geometry_v11.v20.live_relief.layers import Layers
        cam,mask,q,t,_,plane=fixture()
        plane.cam=cam
        plane.candidates=Mock(return_value=(None,mask,None))
        timeline=NS(latest=0,entries=[],selector=NS(plane=plane))
        s=NS(camera=cam,timeline=timeline,failure=None,track=NS(failure=None))
        engine=NS(active=s,closed=False,failure=None,epoch=3,profile=3)
        a=Layers()
        def view(n,status="candidate",expired=False):
            timeline.seq=n
            f=NS(seq=n,q=q,conf=t,trusted=t==0x82,crc=n+400,full=False,profile=3,
                 complete_s=perf_counter()-(1.0 if expired else 0.))
            timeline.selector.previous=s.last=engine.previous=f
            s.log=[(n,status,0)]
            return a.view(engine,NS(single=False,joint=False,seq=n,epoch=3),f)
        layer=view(27)
        self.assertEqual(layer.kind,"live_points")
        self.assertFalse(layer.metric_authorized)
        self.assertIsNone(view(27))
        self.assertIsNone(view(28,"no_target"))
        self.assertIsNone(view(29,"request",True))
        self.assertEqual(plane.candidates.call_count,1)
        y,x=layer.pixels[0,::-1]
        q[y,x]+=5
        self.assertEqual(view(30,"busy").code[0],layer.code[0]+5)
        t[y,x]=0
        self.assertIsNone(view(31))
        s.failure="loss_revoked"
        self.assertIsNone(view(32))

    def test_overlay_is_revocable_and_does_not_seed_another_pose(self):
        c,m,q,t,_,p = fixture()
        sel = NS(locked=NS(occupancy=m),plane=p)
        timeline = NS(latest=1,entries=[NS(issued=1)],selector=sel)
        active = NS(camera=c,timeline=timeline,failure=None,track=NS(failure=None))
        engine = NS(active=active,closed=False,failure=None,epoch=3)
        def live(seq):
            timeline.seq=seq
            engine.previous=active.last=NS(seq=seq,q=q,conf=t,crc=909+seq,full=False)
            active.log=[(seq,"request" if seq==1 else "held",1)]
            return NS(seq=seq,single=False,joint=False,epoch=engine.epoch)
        for event in ("bad","changed","stale","moved","measured","gap","missing","lost"):
            v=temporal.Live()
            t.fill(0x82)
            active.failure = None
            for i in [1,2]:
                self.assertIsNone(v.view(engine,live(i),active.last))
            self.assertEqual(v.view(engine,live(3),active.last).seq,3)
            d=live(4)
            if event=="bad":
                t.fill(0)
            if event=="changed":
                engine.epoch+=1
            if event=="stale":
                d.seq-=1
            if event=="moved":
                active.log=[(4,"uncertain",0)]
            if event=="measured":
                d.single=True
            if event=="gap":
                d=live(5)
            if event=="missing":
                active.failure="loss_revoked"
            if event=="lost":
                active.track.failure="no_foreground"
            self.assertIsNone(v.view(engine,d,active.last))
            t.fill(0x82)
            active.failure=active.track.failure=None
            self.assertIsNone(v.view(engine,live(6),active.last))


if __name__=="__main__":
    main()
