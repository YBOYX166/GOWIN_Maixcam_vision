"""Subpixel Jacobian checks and optical association tests use synthetic data only."""
from dataclasses import replace
import pickle
import unittest

from observations import d, faces, visit, _Serial
from geometry_v11.joint import lines
from geometry_v11.optics.projective import Pose, optical
from geometry_v11.v20 import registration
from geometry_v11.v20.registration import photometry as p, solve, scale, tangent

np, cv2 = d.np, d.cv2
CAM = dict(fx=615., fy=609., cx=320., cy=240., baseline_mm=30.4, d_cx=.23)


def view(degrees, depth=900., ratio=1., pattern=38, *, planar=False):
    # Identity graphics and vertex observations are known *only* to the test.
    angle = np.radians(degrees)
    axes = np.array([[0.,-1.,0.], [np.cos(angle),0.,np.sin(angle)],
                     [-np.sin(angle),0.,np.cos(angle)]])
    pose = Pose(np.array([12., 4., depth]), axes, np.array([162.,260.,105.]), CAM)
    uv = lines.projection(pose.points(), CAM)
    images = []
    random = np.random.default_rng(pattern)
    mark = random.uniform(45.,200.,(45,72)).astype("f")
    if planar:
        mark[:] = 120
    base = np.float32([[0,0],[71,0],[71,44],[0,44]])
    for q in uv:
        h = cv2.getPerspectiveTransform(base, np.float32(q[[1,3,2,0]]))
        image = cv2.warpPerspective(mark, h, (640,480), borderValue=120)
        images.append(cv2.GaussianBlur(image,(0,0),.75))
    seed = Pose(pose.center*ratio, axes, pose.side*ratio, CAM)
    shown = faces.extract(*images, seed.points(), CAM)
    class TestFactor:
        def linearize(self, location, mix):
            xyz, jac, _ = location.differential()
            q, gradient = optical(CAM, xyz, jac)
            return (q-uv).ravel(), gradient.reshape(-1,9), np.ones(32)*2., np.ones(32)
    return visit.Visit(seed, TestFactor(), "test", np.zeros(2), images, images, shown)


class Registration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a, cls.b = view(26.), view(-18., 820.)
        cls.items = [cls.a, cls.b]

    def test_no_identity_from_shape(self):
        self.assertEqual(1, len(faces.links(self.items)))
        for changed in (view(26., pattern=44), view(26., planar=True), None):
            self.assertFalse(faces.links((self.a, changed)))
        with self.assertRaisesRegex(ValueError, "nonindependent_visits"):
            registration.diagnose([self.a, self.a])

    def test_false_print_on_one_eye_and_metric_mismatch(self):
        # Force a valid-looking left nomination with unrelated validation
        # texture on the other camera. No transform may be re-estimated.
        other = view(-18., 820., pattern=96)
        altered = replace(self.b,faces=tuple(replace(f,right=other.faces[0].right)
                          for f in self.b.faces))
        self.assertFalse(faces.links((self.a,altered)))
        original = self.b.pose
        wrong = replace(self.b,pose=replace(original, side=original.side*1.25,
                                          center=original.center*1.25))
        # Even a guaranteed print match cannot repair a 25% contradiction.
        group = next(faces.groups(faces.links(self.items)))
        with self.assertRaisesRegex(ValueError,"rigid_disagreement"):
            solve.Problem.build([self.a, wrong],group)

    def test_must_match_every_direct_pair(self):
        first = faces.links(self.items)[0]
        chain = first, replace(first, i=1, j=2)
        self.assertEqual([len(g[0]) for g in faces.groups(chain)], [2,2])
        closed = chain + (replace(first, i=0, j=2),)
        self.assertEqual([len(g[0]) for g in faces.groups(closed)], [3])
        flipped = tuple(v^2 for v in first.mapping)
        self.assertFalse(list(faces.groups(chain+(replace(first, i=0,j=2,mapping=flipped),))))

    def test_ephemeral(self):
        for data in (self.a, self.b.faces[0], faces.links(self.items)[0]):
            with self.assertRaisesRegex(TypeError, "local_observations"):
                pickle.dumps(data)

    def test_repeat_is_not_a_new_pose(self):
        items = (self.a, view(26.))
        with self.assertRaisesRegex(ValueError,"repeated_optical_pose"):
            solve.Problem.build(items, next(faces.groups(faces.links(items))))
        shared = tuple(replace(v, exposures=frozenset((b"same",))) for v in self.items)
        with self.assertRaisesRegex(ValueError, "overlapping_raw_exposure"):
            solve.Problem.build(shared, next(faces.groups(faces.links(shared))))

    def test_one_group_in_flight(self):
        seen = []
        with _Serial(max_workers=6,thread_name_prefix="local") as schedule:
            rows = schedule.map(lambda x: seen.append(x) or x, range(10))
            self.assertFalse(seen)
            self.assertEqual(next(rows), 0)
            self.assertEqual(seen,[0])
            self.assertEqual(list(rows), list(range(1,10)))

    def test_scale_preserves_left_projection(self):
        bad = view(24., ratio=1.01)
        measured, report = scale.run(bad)
        self.assertLess(report["held_ratio"], 1.)
        q = lines.projection(bad.pose.points(), CAM)
        np.testing.assert_allclose(q[0], measured["left"], atol=1.e-7)
        self.assertLess(abs(measured["dims"][0]/260.-1.), .004)

    def test_lifting(self):
        for order in (np.array([0,1,2]), np.array([0,2,1])):
            pose = self.a.pose
            first = replace(pose, axes=pose.axes[order], side=pose.side[order])
            step = np.random.default_rng(24).normal(size=15)
            delta = step*1.e-6
            forward = solve.step((first,pose),(np.arange(3),order),delta)
            backward = solve.step((first,pose),(np.arange(3),order),-delta)
            numeric = (forward[1].points()-backward[1].points())/2.e-6
            jac = pose.differential()[1] @ p.lifting(pose, order)
            np.testing.assert_allclose(jac @ step[6:], numeric, rtol=1.e-6, atol=1.e-6)
            np.testing.assert_allclose(forward[0].side, forward[1].side[order], atol=1.e-8)

    def test_tile_derivatives(self):
        obj = self.a.pose
        sample = p.Sensor(0, 1, (1,3,2,0), self.a.origin, self.a.fit[1])
        _, _, jac = sample.read(obj, np.eye(9))
        for j in (0,1,2,3,5,6,7,8):
            delta = np.eye(9)[j]*1.e-7
            y = sample.read(obj.step(delta))[0]-sample.read(obj.step(-delta))[0]
            numeric = y.ravel()/2.e-7
            np.testing.assert_allclose(jac[:,j], numeric, rtol=.0001, atol=.00002)

    def test_tangent_pose_jacobian(self):
        origin = self.a.pose
        order = (np.arange(3),)
        pose = solve.step((origin,),order,np.array([1.,-2.,.1,.015,-.020,.03,1.,-1.,2.]))
        _, jac = tangent.displacement(origin,pose[0],order[0])
        for i in range(9):
            delta = np.eye(9)[i]*1.e-6
            values = [tangent.displacement(origin, solve.step(pose,order,k*delta)[0],
                                            order[0])[0] for k in (1.,-1.)]
            approx = (values[0]-values[1])/2.e-6
            np.testing.assert_allclose(approx,jac[:,i],atol=.00002,rtol=.0001)

    def test_joint_derivatives(self):
        problem = solve.Problem.build(self.items, next(faces.groups(faces.links(self.items))))
        poses = problem.seed()
        _, h, b = solve.derivative(problem, poses, "joint", 1)
        np.testing.assert_allclose(h, h.T, atol=1.e-7)
        self.assertGreater(np.linalg.eigvalsh(h).min(), 0.)
        for j in (0,2,5,7,8,9,12,13,14):
            step = np.eye(15)[j]*1.e-7
            targets = [solve.step(poses,problem.order,sign*step) for sign in (1.,-1.)]
            q, r = [solve.derivative(problem, x,"joint",1)[0] for x in targets]
            np.testing.assert_allclose(b[j], (q-r)/2.e-7, atol=.00004, rtol=.0003)

    def test_joint_convergence(self):
        items = [view(26.,ratio=1.005), view(-18.,820., ratio=.996)]
        problem = solve.Problem.build(items, next(faces.groups(faces.links(items))))
        for method in solve.ARMS:
            candidate, report = solve.estimate(problem, method)
            self.assertLessEqual(report["fine_end"], report["fine_start"])
            for k in candidate:
                self.assertIn("dims",k)
                np.testing.assert_allclose(k["dims"], [260.,105.,162.], rtol=.008)
                self.assertIs(k["accuracy_verified"],False)


if __name__=="__main__":
    unittest.main(verbosity=2)
