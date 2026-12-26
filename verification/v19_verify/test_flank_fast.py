"""Synthetic-only A/B. Use --bench for alternating single-core timings."""
import json
import sys
from time import perf_counter_ns
from types import SimpleNamespace
import unittest
from unittest.mock import patch

if __name__ == "__main__":
    from track_limits import restrict
    cpu = restrict()

from dev_roll import np, cv2
from udp_contest_v9 import DTYPE
from geometry_v11 import panels
from geometry_v11.joint import lines, bundle, facets
from geometry_v11.quality import occlusion, visibility
from geometry_v11.v19 import flank, flank_fast as fast


CAM = dict(fx=610.25, fy=612.0, cx=315.625, cy=239.25, d_cx=.414, baseline_mm=30.4)


def dense_rows(q, valid, cam):
    y, x = np.nonzero(valid)
    d = q[y, x] / 64.0 - cam["d_cx"]
    ok = (d > 3.0) & (d < 96.0) & (x > d + 3.0)
    d, x, y = d[ok], x[ok], y[ok]
    rays = panels.rays(np.column_stack([x, y]), cam)
    xyz = rays * (cam["fx"] * cam["baseline_mm"] / d[:, None])
    return y * q.shape[1] + x, d, rays, xyz


def dense_neighbours(rays, b, fb, fold, d, inside):
    predicted = fb * (rays @ b) / fold
    near = inside & (abs(d - predicted) < 0.75)
    return np.flatnonzero(near), predicted[near]


def dense_samples(base, vertical, cam):
    stripe = base[:, None, :] + vertical
    x, y = np.rint(panels.project(stripe, cam)).astype("i").transpose(2, 0, 1)
    return x, y, stripe[:, :, 2]


def dense_contest(eyes, cam, base, vertical, ends, outside, filled, background, local):
    """Independent full-width optical reference, including C-order ties."""
    grid = lines.projection(base[:, None, :] + vertical, cam)
    i = np.arange(len(local))
    left, right = (np.clip(i + delta, 0, len(i) - 1) for delta in (-8, 8))
    step = np.gradient(grid, axis=1)
    unit = step / np.maximum(1.e-6, np.linalg.norm(step, axis=-1))[..., None]
    grad = np.array([lines.sample(im, p + 1.4 * t) - lines.sample(im, p - 1.4 * t)
                     for im, p, t in zip(eyes, grid, unit, strict=True)])
    paired = np.minimum(abs(grad[0]), abs(grad[1])) * (grad[0] * grad[1] > 0.)
    shared = abs((np.sign(grad[0]) * np.clip(paired / 18., 0., 1.)).mean(1))
    images = np.array([lines.sample(im, p) for im, p in zip(eyes, grid, strict=True)])
    loss = np.minimum(1., abs(images[0] - images[1]) / 48.)
    delta = loss[right] - loss[left]
    gap = delta.mean(1)
    dirs = np.gradient(ends, axis=1)
    dirs /= np.maximum(1.e-8, np.linalg.norm(dirs, axis=-1))[..., None]
    across = dirs[..., [1, 0]] * [-1., 1.]
    transverse = np.array([lines.sample(im, p + 1.7 * t) - lines.sample(im, p - 1.7 * t)
                           for im, p, t in zip(eyes, ends, across, strict=True)])
    fall = np.maximum(0., abs(transverse[:, left]) - abs(transverse[:, right]))
    rim = np.minimum(1., fall.min(0).max(1) / 90.)
    paired_score = shared * (1. + .3 * rim)
    occluded = (gap > .18) & (background > .22) & ((delta > .10).mean(1) > .35) & (rim > .24)
    disocclusion = np.where(occluded, gap * (1. + rim), 0.)
    contact = np.where((rim > .24) & (outside < .10) & (filled > .6), rim / (1. + 2. * background), 0.)
    result = np.stack([paired_score, disocclusion, contact])
    result[:, ~local] = 0.
    return result


def sweep(n, cut, seed):
    rng = np.random.default_rng(seed)
    eyes = tuple(rng.integers(0, 256, (480, 640), dtype="u1") for _ in range(2))
    base = np.array([-127., -5., 664.]) + np.arange(n)[:, None] * [.253, .023, .198]
    vertical = np.linspace(-75., 87., 66)[:, None] * [.033, -1., -.09]
    ends = lines.projection(base[:, None, :] + vertical[[0, -1]], CAM)
    local = ((abs(np.arange(n) - cut) <= 19) & (np.arange(n) >= 16)
             & (np.arange(n) + 16 < n) & (rng.random(n) > .25))
    local[cut] = True
    return (eyes, CAM, base, vertical[5:-5], ends, rng.random(n) * .14, rng.random(n),
            rng.random(n), local)


def burst():
    rng = np.random.default_rng(1005)
    raw = np.empty((8, 480, 640), dtype=DTYPE)
    for i, f in enumerate(raw):
        a = f.reshape(-1)
        a["right"] = rng.integers(0, 256, len(a), dtype="u1")
        a["conf"] = rng.integers(0, 256, len(a), dtype="u1")
        a["disp_q"] = rng.integers(0, 6500, len(a), dtype="u2")
        a["conf"][:65536] = 2
        a["disp_q"][:65536] = np.arange(65536, dtype="u2")
        # Exhaust all 256 availability masks with unequal codes for even n.
        a["conf"][:256] = np.where((np.arange(256) >> i) & 1, 2, 0)
        a["disp_q"][:256] = (i * 5 % 8) + 7
        a["conf"][256:512] = np.arange(256, dtype="u1")
    raw.flags.writeable = False
    return tuple(raw)


def cuboid(degrees=32., mirror=False, z=630., width=93.):
    """Rasterise two physical planes independently in each eye. No floor."""
    turn = np.deg2rad(degrees)
    s = -1. if mirror else 1.
    a = np.array([s * np.sin(turn), 0., np.cos(turn)])
    b = np.array([-s * np.cos(turn), 0., np.sin(turn)])
    up = np.array([0., -1., 0.])
    length = 257.
    distance, fold = z * a[2] - width/2, z * b[2] - length/2
    origin = distance * a + fold * b
    foot, cap = -76., 76.
    i, j = np.mgrid[2:254:6, -74:75:6]
    xyz = origin + i.ravel()[:, None] * b + j.ravel()[:, None] * up
    wall = SimpleNamespace(normal=a, distance=distance, xyz=xyz, sigma=.1)
    face = flank.Front(a, distance, b, up, foot, cap, fold + length, fold, xyz, z/CAM["fx"])
    q = np.zeros((480, 640), dtype="u2")
    eyes = []
    fb = CAM["fx"] * CAM["baseline_mm"]
    for eye in (0, 1):
        image = np.full(q.shape, 34, dtype="u1")
        for axis, span, normal, plane, tone in ((b, length, a, distance, 148), (a, width, b, fold, 220)):
            polygon = origin + np.outer([0., span, span, 0.], axis) + np.outer([foot, foot, cap, cap], up)
            uv = panels.project(polygon, CAM, eye)
            mask = np.zeros_like(image)
            cv2.fillConvexPoly(mask, np.rint(uv * 32.).astype("i"), 1, shift=5)
            image[mask != 0] = tone
            if eye == 0:
                y, x = np.nonzero(mask)
                depth = fb * (panels.rays(np.column_stack([x, y]), CAM) @ normal) / plane
                q[y, x] = np.rint((depth + CAM["d_cx"]) * 64.).astype("u2")
        eyes.append(cv2.GaussianBlur(image, (5, 5), .8))
    ev = SimpleNamespace(observed=(q, q > 0), eyes=tuple(eyes), pairs=np.stack([q > 0] * 3), med=np.stack([q] * 3))
    return ev, wall, face, face.vertices(fold + length, width)


def outcome(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except ValueError as exc:
        return type(exc).__name__, str(exc)


def observe(ev, wall, face, module=flank):
    trace = {}
    found = outcome(module.contacts, ev, CAM, wall, trace=trace)
    if isinstance(found, flank.Front):
        found = tuple(x.tobytes() if isinstance(x, np.ndarray) else x for x in vars(found).values())
    return found, trace, tuple(outcome(module.profile, ev, CAM, face, side=side) for side in (False, True))


def reference(ev, wall, face):
    with patch.multiple(fast, rows=dense_rows, neighbours=dense_neighbours,
                        left_samples=dense_samples, contest=dense_contest):
        return observe(ev, wall, face)


class Comparison(unittest.TestCase):
    def identical(self, first, second):
        self.assertEqual(len(first), len(second))
        for a, b in zip(first, second, strict=True):
            self.assertEqual(a.shape, b.shape)
            self.assertEqual(a.dtype, b.dtype)
            self.assertTrue(a.tobytes() == b.tobytes())

    def test_contact_matrix_and_dot_ties(self):
        rng = np.random.default_rng(28)
        q = rng.integers(0, 6650, (480, 640), dtype="u2")
        q[:16] = 1200
        for mask in (rng.random(q.shape) < .46, np.zeros_like(q, bool), np.ones_like(q, bool)):
            for step in (1, -1):
                args = q[:, ::step], mask[:, ::step], CAM
                ref, actual = dense_rows(*args), fast.rows(*args)
                self.identical(ref, actual)
                _, d, rays, _ = ref
                axis = np.array([[.813, .06, .58], [-.812, .065, .57]]).T
                b = axis.T[1]
                p = 18500. * (rays @ b) / 398.
                d[:len(d) // 2] = (p + .75)[:len(d) // 2]
                inside = rng.random(len(d)) < .09
                fields = (rays, b, 18500., 398., d, inside)
                self.identical(dense_neighbours(*fields), fast.neighbours(*fields))
                del ref, actual, d, rays, fields
        for cam in (dict(CAM, fy=602.5), dict(CAM, cx=283.), CAM):
            fields = q, q == 1200, cam
            self.identical(dense_rows(*fields), fast.rows(*fields))
        with self.assertRaises(ValueError):
            fast._rays(*[CAM[k] for k in ("fx", "fy", "cx", "cy")]).flags.writeable = True

    def test_grid_and_full_compatibility(self):
        for n, cut in ((44, 16), (44, 27), (129, 64), (339, 214), (768, 750)):
            args = sweep(n, cut, n + cut)
            base, vertical = args[2:4]
            self.identical(dense_samples(base, vertical, CAM), fast.left_samples(base, vertical, CAM))
            for sparse in (False, True):
                if sparse:
                    args[-1][:] = False
                    args[-1][cut] = True
                block = fast.window(args[-1])
                self.assertLessEqual(block.stop - block.start, 57)
                self.identical([dense_contest(*args)], [fast.contest(*args)])
            args[-1][:] = False
            with self.assertRaisesRegex(ValueError, "no_exterior_step"):
                fast.contest(*args)

    def test_native_lower_median(self):
        raw = burst()
        y, x = np.indices((140, 640), dtype=np.intp)
        for args in ((x, y), (x.ravel()[::-2], y.ravel()[::-2]), (639-x, 479-y)):
            original = occlusion.depths(raw, *args)
            with patch.object(occlusion, "depths", side_effect=AssertionError("unexpected fallback")):
                self.identical(original, fast.depths(raw, *args))
        for args in ((x[:1, :6], y[:1, :6]), (x-1, y), (x.astype("i"), y.astype("i"))):
            self.identical(occlusion.depths(raw, *args), fast.depths(raw, *args))
        changed = (raw[0].copy(), *raw[1:])
        self.identical(occlusion.depths(changed, x, y), fast.depths(changed, x, y))

    def test_geometry_reasons_and_contests(self):
        accepted = ambiguous = 0
        for angle in (26., 33., 46.):
            for mirror in (False, True):
                ev, wall, face, corners = cuboid(angle, mirror)
                ref = facets.flat_challenge(CAM, corners, *ev.observed)
                reused = facets.challenge_interior(CAM, corners, bundle.quantized_observations(CAM, corners, *ev.observed))
                self.assertEqual(ref, reused)
                for fault in ("contrast", "none", "split", "dark", "empty"):
                    if fault == "none":
                        ev.eyes = tuple((34. + (im.astype(float) - 34.) / 5.).astype("u1") for im in ev.eyes)
                    elif fault == "split":
                        ev.med[2] += 23
                    elif fault == "dark":
                        ev.eyes = tuple(np.zeros_like(eye) for eye in ev.eyes)
                    elif fault == "empty":
                        ev.observed[1].fill(False)
                    old = reference(ev, wall, face)
                    new = observe(ev, wall, face)
                    self.assertEqual(old, new)
                    if fault == "contrast" and old[2][1][1] == "ambiguous_silhouette":
                        ambiguous += 1
                    if fault == "none" and new[1] and all(isinstance(test[1], dict) for test in new[2]):
                        accepted += 1
                    if fault == "split":
                        self.assertEqual(new[0][1], "side_moved")
        self.assertEqual(accepted, 6)
        self.assertGreaterEqual(ambiguous, 1)

    def test_visibility_decision(self):
        ev, _, _, corners = cuboid()
        model = dict(corners=corners)
        raw = np.zeros((8, 480, 640), dtype=DTYPE)
        raw["left"], raw["right"] = 84, 84
        raw["disp_q"] = ev.observed[0]
        raw["conf"] = 2
        for occluded in (False, True):
            if occluded:
                # A genuine closer layer explains the two views better than
                # the nominal surfaces. Weak-but-reliable Q6 must still veto.
                texture = np.random.default_rng(220).integers(0, 256, (153, 50), dtype="u1")
                raw["left"][:, 165:318, 254:304] = texture
                raw["right"][:, 165:318, 206:256] = texture
                raw["disp_q"][:, 165:318, 254:304] = 48 * 64
            raw.flags.writeable = False
            primary = outcome(visibility.check, raw, CAM, model)
            with patch.object(occlusion, "depths", side_effect=AssertionError("unexpected fallback")):
                candidate = outcome(visibility.check, raw, CAM, model, depth_sampler=fast.depths)
            self.assertEqual(primary, candidate)
            if occluded:
                self.assertEqual(primary, ("Rejected", "occluding_layer"))
            else:
                self.assertIsInstance(primary, dict)
            raw.flags.writeable = True


def timing(original, candidate, *args):
    times = [[], []]
    for i in range(11):
        for j in (i % 2, 1 - i % 2):
            fn = (original, candidate)[j]
            t0 = perf_counter_ns()
            fn(*args)
            if i:
                times[j].append((perf_counter_ns() - t0) * 1.e-6)
    return np.round(np.percentile(times, [50, 95], axis=1).T, 3).tolist()


def bench():
    rng = np.random.default_rng(91)
    q = rng.integers(300, 5230, (480, 640), dtype="u2")
    for fill in (.22, .72):
        print("contacts rows", fill, timing(dense_rows, fast.rows, q, rng.random(q.shape) < fill, CAM))
    for n in (129, 398, 768):
        args = sweep(n, n//2, n)
        print("photometry", n, timing(dense_contest, fast.contest, *args))
        print("grid", n, timing(dense_samples, fast.left_samples, *args[2:4], CAM))
    ev, wall, face, _ = cuboid()
    ev.eyes = tuple((34. + (im.astype(float) - 34.) / 5.).astype("u1") for im in ev.eyes)
    print("combined contacts + profiles", timing(reference, observe, ev, wall, face))
    raw = burst()
    for n in (4500, 46500, 80000):
        y, x = np.divmod(np.arange(n, dtype=np.intp), 330)
        print("visibility", n, timing(occlusion.depths, fast.depths, raw, x+150, y+114))


if __name__ == "__main__":
    if sys.argv[1:] == ["--bench"]:
        print(json.dumps(dict(cpu=cpu, order="reference then candidate, median and p95 in ms")))
        bench()
    else:
        unittest.main()
