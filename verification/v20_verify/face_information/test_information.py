"""Numerical and graph invariants, no captures or scoring."""
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"registration"/"gram"))
from test_gram import pose,CAM,np
from geometry_v11.v20 import face_information as fi


class Test(unittest.TestCase):
    def test_compressed_gradients_match_finite_differences(self):
        p=fi.projective.Pose.read(pose(32.,20.,860.)["corners"],CAM)
        positive=fi.lines.facing(p.points(),CAM)[1]
        index=positive*fi.lines.BITS
        order=[1,2,0]
        xy=p.center+(positive[:,None]-.5)*p.side[:,None]*p.axes
        rays=xy/xy[:,2,None]
        item=fi.bundle.Interior(index,np.c_[rays,np.arange(3)],np.zeros(3),np.ones(3),(1,1,1))
        d=fi.depth_jacobian(p,item,order)
        def code(x):
            q=p.step(np.r_[x[:6],0.,0.,0.])
            q.side=p.side*np.exp(x[6:][np.argsort(order)])
            return item.error(q.points(),CAM)
        for delta,column in zip(np.eye(9)*1.e-6,d.T,strict=True):
            np.testing.assert_allclose((code(delta)-code(-delta))/2.e-6,column,atol=1.e-6,rtol=1.e-6)

    def test_weighted_nuisance_removal(self):
        rng=np.random.default_rng(88)
        j=rng.normal(size=(150,9))
        axis=np.arange(150)%3
        w=rng.uniform(.05,2.,len(j))
        offsets=rng.normal(size=(3,9))
        bias=offsets[axis]
        centered=fi.profile(j,axis,w,"slope")
        np.testing.assert_allclose(fi.profile(j+bias,axis,w,"slope"),centered,atol=1.e-12)
        np.testing.assert_allclose(fi.profile(j+offsets[0],axis,w,"relative"),
                                   fi.profile(j,axis,w,"relative"),atol=1.e-12)
        for how in fi.METHODS:
            m=fi.profile(j,axis,w,how)
            for x in rng.normal(size=(6,9)):
                e=(j@x)*w
                if how!="absolute":
                    h=w[:,None]*(np.eye(3)[axis] if how=="slope" else np.ones((len(j),1)))
                    e=e-h@np.linalg.lstsq(h,e,rcond=None)[0]
                self.assertAlmostEqual(np.linalg.norm(m@x),np.linalg.norm(e),places=9)

    def test_correlated_depth_rows_never_reduce_information(self):
        rng=np.random.default_rng(22)
        j=rng.normal(size=(28,9))
        native=rng.normal(size=(45,9))
        prior=fi.leverage.precision(j)
        for how in fi.METHODS:
            m=fi.profile(native,np.arange(45)%3,np.ones(45),how)
            now=fi.leverage.precision(np.vstack((j,m)))
            self.assertGreaterEqual(np.linalg.eigvalsh(now-prior).min(),-1.e-8)
            prior=now

    def test_open_cycle_and_missing_information_refused(self):
        graph={0:{1,2},1:{0},2:{0}}
        with self.assertRaisesRegex(ValueError,"no_direct_cycle"):
            fi.propose(0,graph,{}, {},CAM,"slope")
        graph[2].add(1)
        graph[1].add(2)
        with self.assertRaisesRegex(ValueError,"missing_face_information"):
            fi.propose(0,graph,{}, {},CAM,"absolute")

    def test_observed_q6_in_both_axis_orders(self):
        import cv2
        original=pose(35.,17.,930.)
        for mapping in ([0,1,2,3,4,5,6,7],[0,1,4,5,2,3,6,7]):
            corners=np.asarray(original["corners"])[mapping]
            model=dict(original,corners=corners)
            coordinates=fi.lines.projection(corners,CAM)[0]
            q=np.zeros((480,640),np.uint16)
            facing=fi.lines.facing(corners,CAM)
            for k,flag in enumerate(fi.lines.BITS):
                if not np.any(facing[:,k]):
                    continue
                lead=flag if facing[1,k] else 0
                i,j=fi.lines.BITS[fi.lines.BITS!=flag]
                poly=coordinates[lead+np.array([0,i,i+j,j])]
                image=np.zeros_like(q,np.uint8)
                cv2.fillConvexPoly(image,np.rint(poly).astype(np.int32),1)
                y,x=np.nonzero(image)
                n=corners[flag]-corners[0]
                v=((x-CAM["cx"])*n[0]/CAM["fx"]+(y-CAM["cy"])*n[1]/CAM["fy"]+n[2])
                depth=(n@corners[lead])/v
                q[y,x]=np.rint(64.*(CAM["fx"]*CAM["baseline_mm"]/depth+CAM["d_cx"]))
            q.flags.writeable=False
            p=fi.leverage.Observation.read(model,CAM).p
            expected=fi.observations(model,CAM,q,q>0)
            for kind in fi.METHODS:
                self.assertGreaterEqual(np.linalg.eigvalsh(expected[kind].p-p).min(),-1.e-6)
                p=expected[kind].p
                np.testing.assert_allclose(expected[kind].spans,model["dims"])

    def test_untrusted_empty_image_never_certifies(self):
        base=pose(40.,16.,920.)
        with self.assertRaisesRegex(ValueError,"unsupported_volume"):
            fi.observations(base,CAM,np.ones((480,640),np.uint16),
                            np.zeros((480,640),bool))


if __name__=="__main__":
    unittest.main()
