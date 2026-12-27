"""Synthetic checks of independent stereo correspondences and pose constraints."""
import unittest

from dev_roll import np, cv2
import duel_k as k


def _scene(a, b, feature=True, d=21.4):
    # An independent texture field projected analytically into the right view.
    # The input deliberately contains NO Q6 field or initial disparity.
    rng = np.random.default_rng(147)
    y, x = np.mgrid[:480, :640].astype("f")
    texture = cv2.GaussianBlur(rng.normal(size=x.shape).astype("f"), (9, 9), 1.2)
    base = np.float32(110.+texture*(110. if feature else 0.))
    sy = y-.12
    sx = (x+d-a*320.+b*(sy-240.))/(1.-a)
    other = cv2.remap(base, np.float32(sx), np.float32(sy), cv2.INTER_CUBIC)

    def sensor(z):
        return np.uint8(np.clip(np.rint(z+rng.normal(size=z.shape)), 0., 255.))

    frames = [dict(raw_left=sensor(base), raw_right=sensor(.82*other+16.)) for _ in range(4)]
    grid = np.uint32(y*640+x) << 8
    maps = np.stack([grid, grid], axis=-1)
    quad = np.array([[191., 157.], [464., 157.], [464., 326.], [191., 326.]])
    pts = quad.copy()
    pts[:, 0] -= d+a*(quad[:, 0]-320.)+b*(quad[:, 1]-240.)
    return k._eyes(frames, k._lut(maps)), np.stack((quad, pts))


class StereoPlanes(unittest.TestCase):
    def test_tilt_and_radiometric_change(self):
        for a, b in ((.028, -.055), (-.093, .024), (.009, -.13)):
            with self.subTest(slope=(a, b)):
                pair, q = _scene(a, b)
                plane = k._face(pair, q, dict(d_cx=0.))
                self.assertIsNotNone(plane)
                err = plane.code-(plane.x-[320., 240.])@[a, b]-21.4
                self.assertGreater(len(err), 60)
                self.assertLess(abs(np.median(err)), .025)
                self.assertLess(np.mean(abs(err)), .06)
                np.testing.assert_allclose(plane.slope, [a, b], atol=.001)

    def test_no_texture(self):
        eyes, q = _scene(.02, .01, feature=False)
        self.assertIsNone(k._face(eyes, q, dict(d_cx=0.)))

    def test_ambiguous_descriptors(self):
        a = np.array([[120., 30.], [130., 30.]])
        b = np.array([[110., 30.], [100., 30.]])
        desc = np.array([[1., 0.], [1., 0.]])
        x, y = k._nominate((a, desc), (b, desc))
        self.assertEqual(len(x)+len(y), 0)

    def test_no_anchor(self):
        model, _ = k.solve((), {}, None, None, None)
        self.assertEqual(model.get("reason"), "no_metric_anchor")

    def test_orthogonal_pose(self):
        cam = dict(fx=575., fy=590., baseline_mm=33., cx=320., cy=240., d_cx=.15)
        axes = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        axes = axes @ cv2.Rodrigues(np.array([.22, .5, .04]))[0].T
        truth = k.pg.Pose(np.array([18., 14., 800.]), axes, np.array([180., 262., 148.]), cam)
        seed = truth.step(np.array([0., 0., .17, .007, -.005, .002, 0., 0., 0.]))
        pts = truth.points()
        uv = k.lines.projection(pts, cam)
        visible = np.array(k.lines.visible(pts, cam))
        edges = visible[:, :2].repeat(2, axis=0)
        obs = k.lines.Lines(edges, uv[:, visible[:, :2].ravel()], np.ones(len(edges))*.25,
                            np.ones(len(edges)), np.ones(len(edges)), np.ones(len(edges)))
        strokes = k.refine._Edges([obs])
        mask = k.lines.facing(pts, cam)
        index = np.where(mask[1], k.lines.BITS, 0)
        observations = []
        counts = np.zeros(3, int)
        for axis, bit in enumerate(k.lines.BITS):
            if not mask[:, axis].any():
                continue
            origin = index[axis]
            a, b = k.lines.BITS[k.lines.BITS != bit]
            xy = np.mgrid[.1:.99:.2, .1:.99:.2].reshape(2, -1).T
            p = pts[origin]+xy@(pts[np.array([a, b])+origin]-pts[origin])
            observations.append(np.column_stack((p/p[:, 2, None], np.full(len(p), axis),
                                                  cam["fx"]*cam["baseline_mm"]/p[:, 2])))
            counts[axis] = len(p)
        table = np.vstack(observations)
        data = k.bundle.Interior(index, table[:, :4], table[:, 4], np.full(len(table), 10.), tuple(counts))
        updated = seed.step(k._solve_pose(seed, data, strokes))
        self.assertLess(k._loss(updated, data), k._loss(seed, data)/100.)
        np.testing.assert_allclose(updated.side, truth.side, atol=.10)


if __name__ == "__main__":
    unittest.main()
