"""Synthetic-only regressions. No files, device, datasets or labels.

python -s -B verification/v19_verify/test_metric_alternative.py
"""
from dataclasses import replace
from types import SimpleNamespace
import unittest

from dev_roll import cv2, np
from geometry_v11 import measure
from geometry_v11.joint import bundle, lines
from geometry_v11.optics import native, projective as pg
from geometry_v11.quality import slabs
from geometry_v11.v19 import acquire, refine
from udp_contest_v9 import DTYPE
import metric_alternative as alt


CAM = dict(fx=617., fy=602., cx=315.5, cy=231.2, baseline_mm=31.7, d_cx=.35)


def geometry(z=962., yaw=.57, pitch=.31, roll=.032, sizes=(143.,235.,115.)):
    s,c = np.sin(pitch),np.cos(pitch)
    a,b = np.sin(yaw),np.cos(yaw)
    axes = np.array([[0.,-c,-s],[a,-s*b,c*b],[-b,-s*a,c*a]])
    axes = axes@cv2.Rodrigues(np.array([0.,0.,roll]))[0].T
    return pg.Pose(np.array([31.,23.,z]),axes,np.array(sizes),CAM)


def displaced(pose):
    # Simulate a biased ground normal, a signed scale error and uncertain
    # projected end positions. The camera and object sizes are not inputs.
    change = np.array([.39,-.41,.13,.014,-.008,.005,-1.,1.2,-1.1])
    return pose.step(change)


def analytic(pose):
    # Exact image lines and interior rays, with no common-altitude prior.
    v = pose.points()
    uv = lines.projection(v,CAM)
    strokes = []
    for a,b,_ in lines.visible(v,CAM):
        n = np.cross(np.c_[uv[:,a],np.ones(2)],np.c_[uv[:,b],np.ones(2)])
        n /= np.linalg.norm(n[:,:2],axis=1)[:,None]
        strokes.append(SimpleNamespace(ends=(a,b),normals=n,sigma=.32))
    face = lines.facing(v,CAM)
    index = np.where(face[1],lines.BITS,0)
    tile = np.linspace(.14,.86,7)
    u,w = np.meshgrid(tile,tile)
    groups = []
    counts = [0,0,0]
    for k,bit in enumerate(lines.BITS):
        if not face[:,k].any():
            continue
        i = index[k]
        j,l = lines.BITS[lines.BITS!=bit]
        xyz = v[i]+(v[i+j]-v[i])*u.ravel()[:,None]+(v[i+l]-v[i])*w.ravel()[:,None]
        ray = xyz/xyz[:,2:]
        disp = CAM["fx"]*CAM["baseline_mm"]/xyz[:,2]
        groups.append(np.c_[ray,np.full(len(ray),k),disp])
        counts[k] = len(ray)
    points = np.vstack(groups)
    native = bundle.Interior(index,points[:,:4],points[:,4],np.full(len(points),6.),tuple(counts))
    return strokes,native


def render(pose, rng):
    # Integrate a narrow antialiased edge around the actual projected
    # contour. A binary polygon fill would grow a rectangle by a pixel.
    v = pose.points()
    uv = lines.projection(v,CAM)
    face = lines.facing(v,CAM)
    layers = np.full((2,480,640),207.,"f")
    code = np.zeros((480,640),"u2")
    for k,bit in enumerate(lines.BITS):
        if not face[:,k].any():
            continue
        a,b = lines.BITS[lines.BITS!=bit]
        origin = bit if face[1,k] else 0
        corners = uv[:,origin+np.array([0,a,a+b,b])]
        for eye,poly in enumerate(corners):
            lo = np.maximum(np.floor(poly.min(0)).astype(int)-3,0)
            hi = np.minimum(np.ceil(poly.max(0)).astype(int)+4,[640,480])
            y,x = np.ogrid[lo[1]:hi[1],lo[0]:hi[0]]
            area = np.full((len(y),x.size),np.inf)
            for start,end in zip(poly,np.roll(poly,-1,axis=0)):
                n = (end-start)[[1,0]]*[-1.,1.]
                n *= np.sign(n@(poly.mean(0)-start))/np.linalg.norm(n)
                area = np.minimum(area,n[0]*(x-start[0])+n[1]*(y-start[1]))
            layers[eye,y,x] += ((155.,113.,46.)[k]-207.)*np.clip(.5+area,0.,1.)
            if not eye:
                hit = area>3.
                u,t = np.nonzero(hit)
                xx,yy = t+lo[0],u+lo[1]
                ray = np.c_[(xx-CAM["cx"])/CAM["fx"],(yy-CAM["cy"])/CAM["fy"],np.ones(len(u))]
                d = (CAM["fx"]*CAM["baseline_mm"]*(ray@pose.axes[k])/
                     (pose.axes[k]@v[origin]))+CAM["d_cx"]
                code[yy,xx] = np.rint(64*d+rng.normal(0.,1.,len(u))).astype("u2")
    gains = [1.,.95]
    grays = [np.clip(np.rint(cv2.GaussianBlur(im,(7,7),.83)*gain+
             rng.normal(0.,.8,im.shape)),0,255).astype("u1") for im,gain in zip(layers,gains)]
    return dict(left=grays[0],right=grays[1],disp_q=code)


def burst(pose, shift=0):
    first,last = [render(pose,np.random.default_rng(key)) for key in (403,7928)]
    q,r = first["disp_q"],last["disp_q"]
    r[r>0] += shift
    med = np.stack([np.maximum(q,r),q,r])
    pairs = med>0
    eyes = tuple(np.rint(first[key]*.5+last[key]*.5).astype("u1") for key in ("left","right"))
    return SimpleNamespace(items=(last,first,last),med=med,pairs=pairs,
                           eyes=eyes,observed=(med[0],pairs[0]))


def eight_frames(truth, tilt):
    """Eight independently noisy, stationary Q6/luma exposures. No DLL."""
    frames = []
    for i in range(8):
        rendered = render(truth,np.random.default_rng(2027+i))
        f = np.zeros((480,640),DTYPE)
        for k in ("left","right","disp_q"):
            f[k] = rendered[k]
        for k in ("left","right"):
            f["raw_"+k] = f[k]
        f["conf"] = (f["disp_q"]>0).astype("u1")*194
        f.setflags(write=False)
        frames.append(f)
    # Masks are identical for these scenes. Emulate the native upper
    # middle order statistic on the actual independently noisy words.
    q = np.stack([f["disp_q"] for f in frames])
    med = np.stack([np.sort(a,axis=0)[len(a)//2] for a in (q,q[:4],q[4:])])
    pairs = med>0
    eyes = tuple(np.rint(np.mean([f[k] for f in frames],axis=0)).astype("u1")
                 for k in ("left","right"))
    ev = SimpleNamespace(items=(frames[7],frames[3],frames[7]),med=med,
                         pairs=pairs,eyes=eyes,observed=(med[0],pairs[0]))
    seed = displaced(truth)
    initial = dict(measure.geometry(seed.side[[1,2,0]],seed.points(),CAM),method="top")
    n = cv2.Rodrigues(np.array([tilt,0.,0.]))[0]@truth.axes[0]
    chart = native.Chart((n,-truth.points()[0]@n),CAM)
    return acquire.Initial(chart,ev,initial,None,dict(floor_observed=True)),frames


class MetricTests(unittest.TestCase):
    def test_exact_oblique_off_axis_geometry(self):
        for z,yaw,pitch,roll in [(549.,.54,.47,-.05),(907.,.24,.21,.03),
                                 (1620.,.32,.17,-.033),(2440.,.63,.12,.09)]:
            with self.subTest(z=z):
                truth = geometry(z,yaw,pitch,roll)
                start = displaced(truth)
                group = alt.Observations.create(start,*analytic(truth))
                result = group.solve(start)
                np.testing.assert_allclose(result.points(),truth.points(),atol=1.e-4)
                self.assertTrue((group.sensitivity(result)>0.).all())

    def test_six_plane_and_rotation_jacobians(self):
        truth = geometry()
        pose = displaced(truth)
        group = alt.Observations.create(pose,*analytic(truth))
        def advance(delta):
            lo,hi,rotation = delta.reshape(3,3)
            return pg.Pose(pose.center+.5*(lo+hi)@pose.axes,
                           pose.axes@cv2.Rodrigues(rotation)[0].T,pose.side+hi-lo,CAM)
        def residual(p):
            return np.hstack([x[1] for x in group.equations(p)])
        exact = np.vstack([x[0] for x in group.equations(pose)])
        numerical = np.column_stack([(residual(advance(d))-residual(advance(-d)))/2.e-6
                                     for d in 1.e-6*np.eye(9)])
        np.testing.assert_allclose(numerical,exact,atol=1.e-6,rtol=1.e-6)

    def test_new_optical_samples_in_each_half(self):
        for z,yaw,pitch in [(551.,.42,.41),(927.,.57,.31),(1535.,.71,.24)]:
            with self.subTest(z=z):
                truth = geometry(z,yaw,pitch)
                ev = burst(truth)
                seed = displaced(truth)
                trace = {}
                model = alt.solve(ev,seed,trace=trace)
                self.assertLess(np.max(abs(model.side/truth.side-1.)),.01)
                self.assertLess(abs(model.side[0]/truth.side[0]-1.),.006)
                self.assertLess(np.linalg.norm(model.axes[0]-truth.axes[0]),.006)
                self.assertTrue((np.asarray(trace["held_gain"])>0).all())
                self.assertLess(trace["split_px"],1.)

    def test_missing_height_not_generated_by_tilt(self):
        truth = geometry()
        strokes,data = analytic(truth)
        keep = [s for s in strokes if (s.ends[0]|s.ends[1])&1]
        with self.assertRaisesRegex(ValueError,"missing_height_rails"):
            alt.Observations.create(truth,keep,data)

    def test_missing_axis(self):
        truth = geometry()
        strokes,data = analytic(truth)
        keep = [s for s in strokes if (s.ends[0]^s.ends[1])!=1]
        with self.assertRaisesRegex(ValueError,"missing_vanishing_family"):
            alt.Observations.create(truth,keep,data)

    def test_repeated_edges_do_not_increase_coverage(self):
        truth = geometry()
        strokes,data = analytic(truth)
        with self.assertRaisesRegex(ValueError,"few_matched_edges"):
            alt.Observations.create(truth,strokes[:4]*2,data)

    def test_two_scales_are_not_blended(self):
        truth = geometry()
        with self.assertRaisesRegex(ValueError,"inconsistent_folds"):
            alt.solve(burst(truth,shift=40),displaced(truth))

    def test_missing_one_exposure_pair(self):
        truth = geometry()
        ev = burst(truth)
        ev.items[1]["right"][:] = 0
        with self.assertRaisesRegex(ValueError,"few_matched_edges"):
            alt.solve(ev,displaced(truth))

    def test_no_held_gain(self):
        truth = geometry()
        exact = alt.Observations.create(truth,*analytic(truth))
        with self.assertRaisesRegex(ValueError,"no_held_optical_gain"):
            alt._challenge(exact,exact,truth,{})

    def test_prior_basin_unchanged(self):
        truth = geometry()
        ev = burst(truth)
        v = truth.points()
        chart = SimpleNamespace(n=truth.axes[0],h=-truth.axes[0]@v[0],cam=CAM)
        initial = dict(measure.geometry(truth.side[[1,2,0]],v,CAM),method="top")
        pre = slabs.preparation(chart,ev.eyes,*ev.observed,initial,photometry=False)
        bad = replace(truth,side=truth.side*np.array([1.10,1.,1.]))
        with self.assertRaisesRegex(ValueError,"outside_local_basin"):
            refine._admit(pre,bad,initial,{})
        frozen = acquire.Initial(chart,ev,initial,None,dict(floor_observed=False))
        retained = alt.install(frozen,frozen,())
        self.assertIs(retained.proposal,initial)
        self.assertEqual(retained.trace["metric_alternative"]["reason"],"unobserved_floor")
        self.assertNotIn("metric_alternative",frozen.trace)

    def test_eight_frame_installation(self):
        truth = geometry(551.,.42,.41)
        state,frames = eight_frames(truth,.007)
        baseline = acquire.reviewed(replace(state,trace=dict(state.trace)),frames,"refine")
        result = alt.install(state,baseline,frames)
        diag = result.trace["metric_alternative"]
        self.assertTrue(diag["applied"],diag)
        self.assertFalse(diag["accuracy_verified"])
        self.assertIn("review_half_check",result.trace)
        self.assertNotIn("metric_alternative",baseline.trace)
        before = pg.Pose.read(baseline.proposal["corners"],CAM)
        after = pg.Pose.read(result.proposal["corners"],CAM)
        self.assertLess(np.max(abs(after.side/truth.side-1.)),
                        np.max(abs(before.side/truth.side-1.)))
        checks = result.proposal["review"]["checks"]
        self.assertLessEqual(checks["objective"][1],checks["objective"][0])
        self.assertLessEqual(checks["contour_shift_px"],4.)
        self.assertLessEqual(checks["after"],min(.28,checks["before"]+.045))
        self.assertTrue(all(not f.flags.writeable for f in frames))


if __name__=="__main__":
    unittest.main(verbosity=2)
