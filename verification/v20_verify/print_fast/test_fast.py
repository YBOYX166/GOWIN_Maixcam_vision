"""Bit-for-bit checks against the original print association, synthetic only."""
from pathlib import Path
import sys
from unittest import TestCase, main

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "constrained"))
from test_contact import CAM, cv2, ground, np, observation
from geometry_v11.v20 import print_fast as fast, translation
from geometry_v11.v20.faceprint import ties
from geometry_v11.v20.print_fast import matching


def paper(layout, p, seed):
    """Place new random printed sheets in the two pinhole views of each pose."""
    rng = np.random.default_rng(seed)
    floor = translation.Ground(layout.layout, layout.tangent, layout.above)
    state = layout.print_state(p)
    unit = ties.axes(ties.normaliser(layout.layout), state[:9])
    size = CAM["width"], CAM["height"]
    textures, eyes = {}, []
    for j, pose in enumerate(floor.local(state)):
        pair = tuple(np.full(size[::-1], 128, np.uint8) for _ in range(2))
        for z in ties.heads(pose, CAM, unit):
            if z.view != j:
                continue
            dims, scale = ties.chart(state[:9], z.axis, CAM)
            key = z.axis, z.side
            if key not in textures:
                grain = rng.integers(0, 256, tuple(dims[::-1]), dtype="u1")
                textures[key] = cv2.GaussianBlur(grain, (5, 5), .9)
            projection = ties.frame(z, pose, unit, layout.layout.vertical) @ scale
            cv2.warpPerspective(textures[key], projection, size, dst=pair[z.eye],
                                flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_TRANSPARENT)
        for a in pair:
            a.flags.writeable = False
        eyes.append(pair)
    return eyes


class Exact(TestCase):
    def same(self, expected, actual):
        self.assertEqual(expected.shape, actual.shape)
        self.assertEqual(expected.dtype, actual.dtype)
        self.assertTrue(expected.tobytes() == actual.tobytes(), "different numeric bytes")

    def match(self, expected, actual):
        if expected is None:
            self.assertIsNone(actual)
        else:
            self.assertIsNotNone(actual)
            for a, b in zip(expected, actual, strict=True):
                self.same(a, b)


class PixelChecks(Exact):
    def test_order_statistics(self):
        rng = np.random.default_rng(103)
        # Include every percentile phase and jumps across widely spaced bins.
        for n in range(1, 110):
            row = rng.choice(np.array([0, 2, 29, 187, 254, 255], "u1"), (1, n))
            self.same(np.percentile(row, [4, 96]), matching.levels(row))
            for q in (.04, .96):
                jump = np.full((1, n), 251, np.uint8)
                jump[0, :int((n-1)*q)+1] = 7
                self.same(np.percentile(jump, [4, 96]), matching.levels(jump))
        for p in (0, 39, 185, 255):
            blank = np.full((480, 480), p, np.uint8)
            self.same(np.percentile(blank, [4, 96]), matching.levels(blank))

    def test_lut_at_all_codes_and_blur(self):
        rng = np.random.default_rng(783)
        each = np.arange(256, dtype=np.uint8).reshape(16, 16)
        for image in (each, np.tile(each, (8, 5)), rng.integers(0, 256, (480, 480), dtype="u1"),
                      rng.integers(115, 127, (81, 191), dtype="u1"), each[::-1, ::2]):
            original = image.copy()
            for slope in (.18, .36, .72, .96, .98, 1.):
                a, b = (image, slope), (image, 1.)
                self.match(ties.aligned(a, b), fast.aligned(a, b))
            self.same(original, image)

    def test_mask_inclusive_bounds(self):
        for h, w in ((36, 37), (83, 210), (100, 180), (101, 137), (199, 200), (480, 480)):
            margin, limit, mask = matching.rectangle((h, w))
            expected = np.minimum(np.maximum([11., 11.], np.array([w, h])*.11), 22.)
            self.same(expected, margin)
            self.same(np.array([w, h])-expected, limit)
            y, x = np.ogrid[:h, :w]
            self.same(((x >= margin[0]) & (y >= margin[1]) &
                       (x <= limit[0]) & (y <= limit[1])).astype("u1"), mask)
            self.assertFalse(mask.flags.writeable)

    def test_flow_and_refusals(self):
        rng = np.random.default_rng(1973)
        masks = {}
        for h, w in ((35, 230), (49, 50), (93, 151), (196, 230)):
            a = rng.integers(0, 256, (h, w), dtype="u1")
            b = np.roll(a, (1, -2), axis=(0, 1))
            blank = np.zeros_like(a)
            for src, dst in ((a, b), (b, a), (blank, blank), (a, blank)):
                old = ties.correspond(src, dst)
                self.match(old, fast.correspond(src, dst, masks))
            if h >= 93:
                self.assertIsNotNone(fast.correspond(a, a, masks))
        self.assertEqual(len(masks), 3)


class NetworkChecks(Exact):
    def setUp(self):
        visits = [observation(i) for i in range(3)]
        self.old = ground.Ground.make(visits)
        self.new = fast.Ground.make(visits)
        self.same(self.old.start, self.new.start)

    def compare(self, p, images):
        original = self.old.print_net(p, CAM, images)
        candidate = self.new.print_net(p, CAM, images)
        self.assertIs(type(candidate), translation.Network)
        self.assertEqual(original.trace(), candidate.trace())
        for a, b in zip(original.planes, candidate.planes, strict=True):
            self.assertEqual((a.view, a.eye, a.axis, a.side, a.slope),
                             (b.view, b.eye, b.axis, b.side, b.slope))
            self.same(a.focal, b.focal)
        for a, b in zip(original.pairs, candidate.pairs, strict=True):
            self.assertEqual((a.source, a.dest), (b.source, b.dest))
            self.same(a.p, b.p)
            self.same(a.q, b.q)
        if original.pairs:
            state = self.old.print_state(p)
            self.same(original.errors(state), candidate.errors(state))
        return len(original.pairs)

    def test_train_reassociation_and_independent_check(self):
        p = self.old.start
        train = paper(self.old, p, 112)
        self.assertGreater(self.compare(p, train), 0)
        changed = p.copy()
        changed[6::3] += [.001, -.003, .002]
        self.assertGreater(self.compare(changed, train), 0)
        del train
        self.assertGreater(self.compare(changed, paper(self.old, p, 113)), 0)
        # No chart, mask or correspondence can turn a new blank shot positive.
        blank = np.full((720, 1280), 127, np.uint8)
        self.assertEqual(self.compare(p, [(blank, blank)]*3), 0)

    def test_cancellation_and_two_view_guard(self):
        class Stop(RuntimeError):
            pass

        calls = []
        def check():
            calls.append(None)
            if len(calls) == 4:
                raise Stop()

        p = self.old.start
        eyes = paper(self.old, p, 321)
        with self.assertRaises(Stop):
            fast.print_net(self.old, p, CAM, eyes, checkpoint=check)
        self.assertEqual(len(calls), 4)
        self.assertGreater(self.compare(p, eyes), 0)
        two = fast.Ground.make([observation(0), observation(1)])
        with self.assertRaisesRegex(ValueError, "three_print_views_required"):
            two.print_net(two.start, CAM, eyes[:2])


if __name__ == "__main__":
    main()
