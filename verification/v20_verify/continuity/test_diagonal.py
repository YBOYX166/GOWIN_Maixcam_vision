"""Small optical fixtures for a space-diagonal range check, no archive access."""
from pathlib import Path
import sys
import unittest

from analytic import CAM, turn, SIZE, np
sys.path.insert(0, str(Path(__file__).resolve().parents[3]/"software/host_pc"))
from geometry_v11.v20.continuity import diagonal as diag
from geometry_v11.v20.continuity.borders import Pose, projection
from geometry_v11.v20.wire import DTYPE


def scene(angle=42., depth=1280.):
    seed, eyes = turn(angle, SIZE, "unique", 0., 0., depth)
    pose = Pose.read(seed, CAM)
    row = np.asarray(seed["corners"])
    ray = projection(pose.xyz()[[1, 5, 2, 6, 3, 7]], CAM)
    return seed, eyes, ray, row.mean(0)


def samples():
    seed, eyes, _, _ = scene()
    # The fixture paints the two visible walls from the supplied analytical
    # vertices, independently of the estimator's line equations.
    f = np.zeros((720, 1280), dtype=DTYPE)
    f["left"], f["right"] = eyes
    vertices = np.asarray(seed["corners"])
    uv = projection(vertices, CAM)[0]
    for quad in ((0,1,3,2),(4,5,1,0)):
        q = uv[list(quad)]
        x0,y0 = np.floor(q.min(0)).astype(int)
        x1,y1 = np.ceil(q.max(0)).astype(int)
        yy,xx = np.mgrid[y0:y1,x0:x1].reshape(2,-1)
        from cv2 import fillConvexPoly
        mask = np.zeros(f.shape, "u1")
        fillConvexPoly(mask, np.rint(q).astype("i"), 1)
        keep = mask[yy,xx].astype(bool)
        xx,yy = xx[keep], yy[keep]
        p = vertices[list(quad)]
        normal = np.cross(p[1]-p[0],p[-1]-p[0])
        rays = np.stack([(xx-CAM["cx"])/CAM["fx"],(yy-CAM["cy"])/CAM["fy"],np.ones(len(xx))])
        d = CAM["fx"]*CAM["baseline_mm"]*(normal@rays)/(normal@p[0])+CAM["d_cx"]
        f["disp_q"][yy,xx] = np.rint(64*d)
        f["conf"][yy,xx] = 2
    frames = []
    for j in range(8):
        s = f.copy()
        s["left"][0,0] = 1+j
        s["right"][0,0] = 31+j
        frames.append(s)
    return seed, frames


class Projective(unittest.TestCase):
    def test_center_and_scale(self):
        for degree in (21.,42.,63.):
            seed, _, p, expected = scene(degree)
            for k in (0,1):
                np.testing.assert_allclose(diag.center(p[k]),projection(expected[None], CAM)[k,0],
                                           atol=1.e-8,rtol=0.)
            # Pixel average is biased even on a perfect camera.
            if degree==63:
                self.assertGreater(np.linalg.norm(diag.center(p[0])-p[0][:4].mean(0)),1.)
            # Use native disparity at the six exact endpoints as an analytic
            # control. The full rasterized test below uses interior pixels only.
            a = np.vstack([diag.design(p[0], i, p[0][list(face)])
                           for i,face in enumerate(diag.WALLS)])
            order = np.ravel(diag.WALLS)
            q = (p[0,order,0]-p[1,order,0])-CAM["d_cx"]
            coeff = np.linalg.lstsq(a,q,rcond=None)[0]
            box,trace = diag.unfold(p,coeff,CAM)
            np.testing.assert_allclose(box["xyz"],expected,atol=1.e-8)
            np.testing.assert_allclose(box["dims"],SIZE,atol=1.e-8)
            self.assertAlmostEqual(box["rig_range_mm"],
                np.linalg.norm(expected-[CAM["baseline_mm"]/2,0,0]),places=7)
            self.assertLess(trace["center_span_mm"],1.e-7)
            bad = p.copy()
            bad[1,:2,0] += 4
            with self.assertRaisesRegex(ValueError,"right_tip_disagreement"):
                diag.unfold(bad,coeff,CAM)

    def test_no_fallback(self):
        seed,frames = samples()
        self.assertEqual(diag.analyze(frames,CAM,None)["reason"],"no_seed")
        self.assertEqual(diag.analyze(frames*2,CAM,seed)["reason"],"unexpected_sampling")
        self.assertEqual(diag.analyze([frames[0]]*8,CAM,seed)["reason"],"duplicate_images")
        for f in frames:
            f["conf"][:] = 0
        self.assertIsNone(diag.analyze(frames,CAM,seed)["model"])

    def test_scaled_initial_pose_not_a_ruler(self):
        seed,frames = samples()
        result = diag.analyze(frames,CAM,seed)
        self.assertEqual(result["reason"],"supported")
        self.assertFalse(result["metric_authorized"])
        # Change the scale and depth of the proposal while preserving the left image.
        shifted = dict(corners=1.025*np.asarray(seed["corners"]))
        repeat = diag.analyze(frames,CAM,shifted)
        self.assertEqual(repeat["reason"],"supported")
        ref = np.asarray(seed["corners"]).mean(0)
        for doc in (result,repeat):
            self.assertLess(np.linalg.norm(doc["model"]["xyz"]-ref),1.)
        for f in frames[4:]:
            f["disp_q"][f["conf"]==2] += 256
        self.assertIsNone(diag.analyze(frames,CAM,seed)["model"])


if __name__=="__main__":
    unittest.main()
