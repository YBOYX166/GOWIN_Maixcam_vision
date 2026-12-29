"""Small synthetic stereo solids only. No capture access or native build."""
from copy import deepcopy
import os
from pathlib import Path
import site
import sys
from types import SimpleNamespace
import unittest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[2]/"software/host_pc")]
if __name__ == "__main__":
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    if os.name == "nt":
        sys.path.insert(0, str(HERE.parent/"real_rim"))
        import memory_guard
        memory_guard.restrict()
    if sys.flags.no_user_site:
        sys.path.append(site.getusersitepackages())

import cv2
import numpy as np
if __name__ == "__main__":
    cv2.setNumThreads(1)

from geometry_v11 import field_corner, measure, panels
from geometry_v11.joint import bundle, lines
from udp_contest_v9 import DTYPE
import paired_scale as ps


def _scene(error=.015, *, q_bias=0., different=False, missing=False, mirror=False, tilt=0.):
    cam = dict(fx=274., fy=272., baseline_mm=26., d_cx=.35, cx=116., cy=98., width=232, height=196)
    axes = np.array([[0., -1., 0.], [.8, 0., .6], [-.6, 0., .8]])
    c, s = np.cos(tilt), np.sin(tilt)
    axes = axes@np.array([[1., 0., 0.], [0., c, s], [0., -s, c]])
    length = np.array([158., 172., 136.])
    xyz = np.array([18., 0., 470.])
    mid = np.array([.5*cam["baseline_mm"], 0., 0.])
    v = xyz+((lines.COEFFICIENTS-.5)*length)@axes
    truth = measure.geometry(length[[1, 2, 0]], v, cam)
    start = mid+(v-mid)*(1.+error)
    seed = measure.geometry(length[[1, 2, 0]]*(1.+error), start, cam)
    seed["method"] = "walls"
    h, w = cam["height"], cam["width"]
    q = np.zeros((h, w), "u2")
    eyes = []
    # Antialias exact planar boundaries on a small subpixel lattice. The
    # independent right-eye intensities have a different offset and gain.
    for eye, palette in enumerate(((22, 119, 227), (39, 93, 161))):
        xy = panels.project(v, cam, eye)
        sx, sy = 16, 4
        im = np.full((h*sy, w*sx), palette[0], "u1")
        for k in (1, 2):
            bit = 2 if k == 1 else 4
            quad = xy[[0, 1, bit+1, bit]]
            poly = (quad+.5)*[sx, sy]-.5
            cv2.fillConvexPoly(im, np.rint(poly).astype("i"), palette[k])
            if eye == 0:
                mask = np.zeros_like(q, "u1")
                cv2.fillConvexPoly(mask, np.rint(quad).astype("i"), 1)
                y, x = np.nonzero(mask)
                r = panels.rays(np.c_[x, y], cam)
                normal = axes[3-k]  # perpendicular to both the height and the drawn width
                d = cam["fx"]*cam["baseline_mm"]*(r@normal)/(v[0]@normal)
                q[y, x] = np.rint(64.*(d+cam["d_cx"]+q_bias)).astype("u2")
        eyes.append(cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA))
    if mirror:
        eyes[1] = 255-eyes[1]
    if missing:
        q[:] = 0
    frames = []
    for i in range(8):
        f = np.zeros(q.shape, DTYPE)
        f["left"] = eyes[0]
        f["right"] = np.roll(eyes[1], 1, axis=1) if different and i >= 4 else eyes[1]
        f["raw_left"], f["raw_right"] = f["left"], f["right"]
        f["raw_left"][0, 0] = f["raw_right"][0, 0] = i
        f["disp_q"], f["conf"] = q, np.where(q, 194, 0)
        f.flags.writeable = False
        frames.append(f)
    ev = SimpleNamespace(items=(frames[7], frames[3], frames[7]), eyes=tuple(eyes),
                         med=np.stack([q]*3), pairs=np.stack([q > 0]*3), observed=(q, q > 0))
    chart = field_corner.Chart((axes[0], -axes[0]@v[0]), cam)
    state = SimpleNamespace(chart=chart, proposal=seed, evidence=ev,
                            trace={"floor_observed": True}, zones=None)
    return frames, cam, state, truth


class PairedScale(unittest.TestCase):
    def test_both_directions_including_release(self):
        for error in (.015, -.012):
            frames, cam, baseline, truth = _scene(error)
            before, data = deepcopy(baseline.proposal), [f.tobytes() for f in frames]
            out, info = ps.solve(frames, cam, baseline)
            self.assertIn("dims", out, (out, info))
            self.assertFalse(out["accuracy_verified"])
            self.assertEqual(baseline.proposal, before)
            self.assertEqual([f.tobytes() for f in frames], data)
            self.assertTrue(all(type(val) in (float, int) for val in info.values()))
            for key in ("dims", "rig_range_mm"):
                np.testing.assert_allclose(out[key], truth[key], rtol=.004)
            for key in ("left", "right"):
                np.testing.assert_allclose(np.array(before[key])[:, 1], np.array(out[key])[:, 1])
            mean = lambda p: (np.array(p["left"])+np.array(p["right"]))/2.
            np.testing.assert_allclose(mean(out), mean(before))

    def test_fixed_ray_inverse_both_oblique_walls(self):
        _, cam, state, _ = _scene(.025)
        v = np.asarray(state.proposal["corners"])
        dc = cam["fx"]*cam["baseline_mm"]/v[:, 2].mean()
        tiles = bundle.quantized_observations(cam, v, *state.evidence.observed)
        delta = ps._faces(tiles, cam, v, dc)
        self.assertEqual(set(delta), {1, 2})
        for shift in delta.values():
            self.assertAlmostEqual(shift, dc*.025, delta=.005)

    def test_common_shift_of_both_edges_cancels(self):
        frames, cam, state, _ = _scene(tilt=.10)
        v = np.asarray(state.proposal["corners"])
        dc = cam["fx"]*cam["baseline_mm"]/v[:, 2].mean()
        original = ps._rims(frames[:4], cam, v, dc)
        self.assertGreaterEqual(len(original), 2)
        shifted = ps._rims([np.roll(f, 1, axis=1) for f in frames[:4]], cam, v, dc)
        self.assertEqual(shifted.keys(), original.keys())
        for key, shift in original.items():
            self.assertAlmostEqual(shift, dc*.015, delta=.06)
            self.assertAlmostEqual(shift, shifted[key], delta=.02)

    def test_unobservable_common_baseline_error(self):
        # Scaling the camera baseline and every 3D coordinate together
        # leaves both images and the original Q6 codes unchanged.
        frames, cam, state, _ = _scene()
        out, _ = ps.solve(frames, cam, state)
        ratio = 1.03
        cam = dict(cam, baseline_mm=ratio*cam["baseline_mm"])
        state.chart = field_corner.Chart((state.chart.n, ratio*state.chart.h), cam)
        seed = state.proposal
        larger = measure.geometry(np.asarray(seed["dims"])*ratio, np.asarray(seed["corners"])*ratio, cam)
        state.proposal = dict(larger, method="walls")
        changed, details = ps.solve(frames, cam, state)
        self.assertIn("dims", changed, (changed, details))
        np.testing.assert_allclose(changed["dims"], np.asarray(out["dims"])*ratio)
        np.testing.assert_allclose(changed["left"], out["left"])
        np.testing.assert_allclose(changed["right"], out["right"])

    def test_stationary_no_change_and_missing_right_view(self):
        frames, cam, state, _ = _scene(0.)
        self.assertIn(ps.solve(frames, cam, state)[0]["reason"], ("scale_direction", "scale_step"))
        frames = [f.copy() for f in frames]
        for frame in frames:
            frame["right"] = 0
            frame.flags.writeable = False
        state.evidence.items = frames[7], frames[3], frames[7]
        self.assertEqual(ps.solve(frames, cam, state)[0], {"reason": "edge_missing"})

    def test_conflicts(self):
        for options, reason in ((dict(q_bias=-.55), "scale_direction"),
                                (dict(missing=True), "unsupported_volume"),
                                (dict(different=True), "edge_changed"),
                                (dict(mirror=True), "edge_missing")):
            with self.subTest(options=options):
                frames, cam, state, _ = _scene(**options)
                self.assertEqual(ps.solve(frames, cam, state)[0], {"reason": reason})

    def test_no_anchor_or_stale_burst(self):
        frames, cam, state, _ = _scene()
        self.assertEqual(ps.solve(frames, cam, None)[0], {"reason": "no_metric_anchor"})
        self.assertEqual(ps.solve(frames[::-1], cam, state)[0], {"reason": "burst_mismatch"})

    def test_minimax_step_and_veto(self):
        for sign in (-1., 1.):
            values = sign*np.array([.16, .12, .21, .18])
            step = ps._step(values)
            errors = abs(1.-step/values)
            self.assertAlmostEqual(errors[1], errors[2])
            self.assertTrue(np.all(errors < 1.))
        for values in ((.1, -.1), (.1, 0.), (.7, .8), (.005, .01), (.11, .56)):
            with self.assertRaises(ValueError):
                ps._step(values)


if __name__ == "__main__":
    try:
        unittest.main()
    finally:
        if os.name == "nt":
            print(memory_guard.peak())
