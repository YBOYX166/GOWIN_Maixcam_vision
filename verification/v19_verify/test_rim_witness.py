"""VGA pinhole fixtures built entirely in memory. No field data or I/O.

python -s -B verification/v19_verify/test_rim_witness.py
"""
from types import SimpleNamespace
import unittest

import numpy as np

import rim_witness as rim


CAM = dict(fx=612., fy=604., cx=312.2, cy=237.7, baseline_mm=30.4, d_cx=.1875)
Y,X = np.ogrid[:480,:640]
FB = CAM["fx"]*CAM["baseline_mm"]
BACKGROUND = 7.5


def scene(yaw=31., roll=0., z=540., reverse=False, shift=0., sparse=False):
    # Ray-intersect two actual rectangles and a more distant plane.
    # Opposite contrast comes from a single radiance step on that distant
    # plane. Different portions are occluded in the two viewpoints.
    p,r = np.deg2rad([yaw,roll])
    R = np.array([[np.cos(r),-np.sin(r),0.],[np.sin(r),np.cos(r),0.],[0.,0.,1.]])
    up = R@np.array([0.,-1.,0.])
    front = R@np.array([np.cos(p),0.,np.sin(p)])
    side = R@np.array([-np.sin(p),0.,np.cos(p)])
    mid = np.array([18.+shift,0.,z])
    fold = mid+np.array([-61.,61.])[:,None]*up
    width,length = 175.,135.
    corners = np.vstack((fold,fold+width*front,fold+length*side,
                         fold+width*front+length*side))
    face = SimpleNamespace(normal=side, tangent=front, up=up, distance=mid@side,
                           fold=mid@front, foot=fold[0]@up, cap=fold[1]@up)
    # At zero roll the outward left line is vertical, so this exact static
    # world discontinuity lies between the two eye-specific background rays.
    tip = corners[4:6].mean(0)
    xsplit = ((tip[0]-.5*CAM["baseline_mm"])*CAM["fx"]/tip[2] +
              CAM["cx"]+.5*(BACKGROUND-CAM["d_cx"]))
    eye_data = []
    for eye in (0,1):
        dx = eye*CAM["baseline_mm"]
        u = (X-CAM["cx"]+eye*CAM["d_cx"])/CAM["fx"]
        v = (Y-CAM["cy"])/CAM["fy"]
        def dot(vec):
            return u*vec[0]+v*vec[1]+vec[2]
        q = np.full((480,640),BACKGROUND)
        im = np.full((480,640),211,"u1")
        if reverse:
            im[:,X[0]+eye*BACKGROUND<xsplit] = 19
        for normal,axis,span,gray in ((side,front,width,136),(front,side,length,95)):
            denom = dot(normal)
            hit = (mid@normal-dx*normal[0])/np.where(abs(denom)>1.e-7,denom,1.)
            along = hit*dot(axis)+dx*axis[0]-mid@axis
            vertical = hit*dot(up)+dx*up[0]-mid@up
            valid = (hit>0)&(along>=0)&(along<=span)&(abs(vertical)<=61.)
            q[valid] = FB/hit[valid]+CAM["d_cx"]
            im[valid] = gray
        eye_data.append((im,q))
    (left,d),(right,dr) = eye_data
    xr = np.rint(X-d).astype(int)
    ok = (xr>=3)&(abs(dr[Y,xr.clip(0,639)]-d)<.7)
    if sparse:
        ok &= np.random.default_rng(30871).random(ok.shape)>.29
        ok &= (abs(d-np.roll(d,2,1))<1.) & (abs(d-np.roll(d,-2,1))<1.)
    code = np.where(ok,np.rint(d*64.),0.).astype("u2")
    return dict(left=left,right=right,disp_q=code),corners,face


def evidence(last, first=None):
    for f in (last,first):
        if f is not None:
            f.setdefault("conf", (f["disp_q"]>0).astype("u1")*194)
    items = (last,first if first is not None else last,last)
    med = np.stack([s["disp_q"] for s in items])
    valid = med > 0
    for a in (med,valid,*(v for item in items for v in item.values())):
        a.setflags(write=False)
    return SimpleNamespace(med=med,pairs=valid,items=items)


def edge_x(c, i, eye=0):
    p = c[i:i+2].mean(0)
    return ((p[0]-eye*CAM["baseline_mm"])*CAM["fx"]/p[2]+CAM["cx"]
            -eye*CAM["d_cx"])


class RimTests(unittest.TestCase):
    def rejected(self, ev, c, i, reason):
        log = {}
        with self.assertRaisesRegex(ValueError, reason):
            rim.edge(ev,CAM,c[:2],c[i:i+2],trace=log)
        self.assertIn("reason",log)

    def test_both_normals_roll_and_range(self):
        for yaw,roll,z in ((31.,0.,540.),(18.,7.,510.),(40.,-9.,730.),
                           (27.,10.,1130.),(25.,0.,475.)):
            with self.subTest(yaw=yaw,roll=roll,z=z):
                item,c,_ = scene(yaw,roll,z)
                info = rim.check(evidence(item),CAM,c)
                for line in info.values():
                    self.assertLess(line["drift_px"],.01)
                    self.assertGreater(min(line["common"]),1)

    def test_profile_keeps_estimate(self):
        item,c,face = scene(sparse=True)
        ev = evidence(item)
        for side,i in ((False,2),(True,4)):
            p = np.linalg.norm(c[i]-c[0])
            out,log = rim.profile(ev,CAM,face,side=side,position=p)
            self.assertEqual(out,p)
            self.assertIn("common",log)

    def test_background_polarity_change_and_disocclusion(self):
        item,c,_ = scene(reverse=True)
        x = round(edge_x(c,4))
        # An ordinary 5-pixel probe would hit a missing Q6 measurement.
        self.assertEqual(item["disp_q"][237,x-5],0)
        info = rim.edge(evidence(item),CAM,c[:2],c[4:6])
        self.assertGreater(info["windows"][0]["opposite_sign"],30)

    def test_unknown_depth_is_not_exterior(self):
        item,c,_ = scene()
        item["disp_q"][item["disp_q"]==int(BACKGROUND*64)] = 0
        self.rejected(evidence(item),c,2,"no_joint_rim_support")

    def test_wrong_disparity_in_disoccluded_zone(self):
        item,c,_ = scene()
        x = round(edge_x(c,4))
        item["disp_q"][:,:x] = 0
        # Fabricated far votes that project onto the occupied right face.
        item["disp_q"][:,x-8:x] = int(BACKGROUND*64)
        self.rejected(evidence(item),c,4,"no_joint_rim_support")

    def test_receding_plane_is_not_far_background(self):
        for i,sign in [(2,1),(4,-1)]:
            item,c,_ = scene()
            # Keep the printed step, the endpoints and even the far wall
            # farther out, but supply a real continuation of the same plane.
            x = round(edge_x(c,i))
            alt = 4 if i==2 else 2
            normal = c[alt]-c[0]
            for dx in range(3,14):
                u = x+sign*dx
                d = FB*((u-CAM["cx"])/CAM["fx"]*normal[0]+normal[2])/(normal@c[0])
                item["disp_q"][205:268,u] = round(64*(d+CAM["d_cx"]))
            self.rejected(evidence(item),c,i,"wall_continues")

    def test_foreground_in_either_eye(self):
        for eye in (0,1):
            item,c,_ = scene()
            # The right blocker sits far beyond a local left-eye search.
            q = 56.
            x = round(edge_x(c,2,eye)+eye*q)
            item["disp_q"][210:238,x+2:x+7] = round(q*64)
            self.rejected(evidence(item),c,2,"foreground_occlusion")

    def test_transverse_rim_must_terminate(self):
        item,c,_ = scene()
        x = round(edge_x(c,2))
        item["left"][:,x+1:x+9] = item["left"][:,x-4:x-3]
        self.rejected(evidence(item),c,2,"unconfirmed_junctions")

    def test_parallel_print_and_silhouette(self):
        item,c,_ = scene()
        for eye,key in enumerate(("left","right")):
            x = round(edge_x(c,2,eye))
            item[key][202:272,x-5:x-3] = 19
        self.rejected(evidence(item),c,2,"competing_edges")

    def test_proposed_inner_stripe(self):
        item,c,_ = scene()
        c[2:4] += .07*(c[:2]-c[2:4])
        for eye,key in enumerate(("left","right")):
            x = round(edge_x(c,2,eye))
            item[key][185:288,x:x+3] = 241
        self.rejected(evidence(item),c,2,"wall_continues")

    def test_terminal_code_is_required(self):
        item,c,_ = scene()
        first = {k:v.copy() for k,v in item.items()}
        first["conf"] = (first["disp_q"]>0).astype("u1")*194
        first["conf"][first["disp_q"]==int(BACKGROUND*64)] = 2
        self.rejected(evidence(item,first),c,2,"no_joint_rim_support")

    def test_two_eyes_must_localize_the_same_line(self):
        item,c,_ = scene()
        x = round(edge_x(c,2,1))
        item["right"][196:277,x-8:x+8] = 136
        self.rejected(evidence(item),c,2,"no_joint_rim_support")

    def test_luma_and_depth_on_different_rows(self):
        item,c,_ = scene()
        x = round(edge_x(c,2))
        item["left"][196:237,x-8:x+8] = 136
        item["disp_q"][237:,x+1:] = 0
        self.rejected(evidence(item),c,2,"no_joint_rim_support")

    def test_disjoint_halves(self):
        item,c,_ = scene()
        first = {k:v.copy() for k,v in item.items()}
        item["disp_q"][1::2] = 0
        first["disp_q"][::2] = 0
        self.rejected(evidence(item,first),c,2,"disjoint_rim_evidence")

    def test_moving_optical_contour(self):
        item,c,_ = scene()
        first = {k:v.copy() for k,v in item.items()}
        for key in ("left","right"):
            first[key][195:279] = np.roll(first[key][195:279],1,axis=1)
        self.rejected(evidence(item,first),c,2,"moving_rim|no_joint_rim_support")

    def test_clipped_or_degenerate(self):
        item,c,_ = scene()
        ev = evidence(item)
        self.rejected(ev,c,0,"degenerate_rim")
        c[:,0]+=250.
        self.rejected(ev,c,2,"truncated_rim")


if __name__=="__main__":
    unittest.main(verbosity=2)
