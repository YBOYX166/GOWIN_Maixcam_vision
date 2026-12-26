"""Current production survey versus its scalar baseline on synthetic data."""
from contextlib import nullcontext
import sys
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from dev_roll import cv2, np

from survey_fast import original, original_refit, original_location, original_edges
from geometry_v11 import measure
from geometry_v11.field_lab import panel
from geometry_v11.quality import cloud_profile as cloud
from geometry_v11.studio import chart_refresh, chart_sample, chart_strips, patch_witness, survey

CAM = dict(fx=600., fy=600., cx=320., cy=240., baseline_mm=30., d_cx=0.)


def scene(d=18, *, seed=51, mode="face", half=(100, 62), offset=(0, 0)):
    rng = np.random.default_rng(seed)
    x, y = 320+offset[0], 240+offset[1]
    w, h = half
    l, r, t, b = x-w, x+w, y-h, y+h
    roi = np.s_[t:b+1, l:r+1]
    left = np.full((480, 640), 39, dtype="u1")
    left[roi] = rng.integers(132, 242, size=left[roi].shape, dtype="u1")
    left = cv2.GaussianBlur(left, (5, 5), .85)
    right = np.roll(left, -d, axis=1)
    q = np.full(left.shape, d*32, dtype="u2")
    c = np.full_like(left, 195)
    q[roi] = d*64
    if mode == "wrong_eye":
        right[:] = rng.integers(0, 255, right.shape, dtype="u1")
    elif mode == "no_texture":
        left.fill(140)
        right.fill(138)
    elif mode == "unbounded":
        q.fill(64*d)
    elif mode == "no_axis":
        c.fill(194)
    elif mode == "cover":
        q[:, x-12:x+12] = d*104
    elif mode == "weak":
        q[roi] = 0
    elif mode == "noise":
        q[roi] += rng.integers(-4, 5, q[roi].shape, dtype="i2").astype("u2")
    data = left, right, q, c
    for a in data:
        a.flags.writeable = False
    payload = cloud.reference(q, c, cloud.coefficients(CAM)).tobytes()
    hardware = dict(x0=x-18, x1=x+18, y0=y-14, y1=y+14)
    face = dict(left=[[l, t], [r, t], [r, b], [l, b]])
    depth = 18000./d
    # A small printed area is not wide enough to see both depth breaks.
    # Only the wider three-line search can supply a native record here.
    request = dict(normal=[0., 0., 1.], distance=depth,
                   bounds=[[x-30, y-24], [x+30, y+24]],
                   span=dict(origin=[offset[0]*depth/600., offset[1]*depth/600., depth],
                             axis=[1., 0., 0.], limits=[-w, w], interval=[-h*.7, h*.7],
                             guides=[(-1, -h), (1, h)]))
    return data, payload, hardware, face, request


def call(func, *args):
    try:
        return "ok", func(*args)
    except measure.NUMERIC as exc:
        return type(exc).__name__, str(exc)


def canonical(obj):
    """Include exact float encodings, signed zero, discrete codes and types."""
    if isinstance(obj, dict):
        return ("dict", sorted((k, canonical(v)) for k, v in obj.items()))
    if isinstance(obj, (tuple, list)):
        return type(obj).__name__, [canonical(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.dtype.str, obj.shape, obj.tobytes()
    if isinstance(obj, np.generic):
        return obj.dtype.str, obj.tobytes()
    if isinstance(obj, float):
        return "float", obj.hex()
    return type(obj).__name__, obj


def comparison(test, ref, new, *args):
    first = call(ref, *args)
    second = call(new, *args)
    test.assertEqual(canonical(first), canonical(second))
    return second


def regular(data, cam, chart, lo, hi, posts):
    sides = [(0, -1), (0, 1)] if posts else [(0, -1), (0, 1), (1, -1), (1, 1)]
    return [panel.scan(data, cam, chart, np.eye(2), lo, hi, k, side, 5.) for k, side in sides]


def batched(data, cam, chart, lo, hi, posts):
    return chart_strips.scans(data, cam, chart, lo, hi, posts=posts)


class Survey(unittest.TestCase):
    def test_plane_and_span(self):
        passed = [0, 0]
        for d in (6, 9, 18, 36):
            for n, offset in enumerate(((0, 0), (-71, 26), (109, -67))):
                for mode in ("face", "noise"):
                    data, payload, seed, face, request = scene(d, seed=310*d+n, mode=mode, offset=offset)
                    with self.subTest(d=d, offset=offset, mode=mode):
                        found, plane = comparison(self, original_refit, chart_refresh.refit, data, CAM, face, seed)
                        if found == "ok":
                            passed[0] += 1
                            self.assertFalse(plane["thickness_observed"])
                            self.assertEqual(len(plane["exterior"]), 4)
                            self.assertEqual(len(plane["contrast"]), 4)
                            self.assertIs(chart_sample.confirm(data, CAM, plane), plane)
                        found, loc = comparison(self, original, survey.locate, data, CAM, payload, request)
                        if found == "ok":
                            passed[1] += 1
                            self.assertIn("rim", loc)
                            self.assertIn("ordinal", loc["record"])
                        for a in data:
                            self.assertFalse(a.flags.writeable)
        self.assertGreaterEqual(min(passed), 20, passed)

    def test_common_failure_and_two_branches(self):
        for mode in ("face", "weak", "wrong_eye", "no_axis", "no_texture", "unbounded", "cover"):
            data, payload, seed, face, request = scene(mode=mode)
            with self.subTest(mode=mode):
                comparison(self, original_refit, chart_refresh.refit, data, CAM, face, seed)
                got, value = comparison(self, original, survey.locate, data, CAM, payload, request)
                if mode != "face":
                    self.assertNotEqual(got, "ok", value)
                bare = {k: request[k] for k in ("normal", "distance", "bounds")}
                comparison(self, original, survey.locate, data, CAM, payload, bare)
                wide = dict(request, bounds=[[221, 179], [419, 301]])
                got, value = comparison(self, original, survey.locate, data, CAM, payload, wide)
                if mode == "face":
                    self.assertEqual(got, "ok")
                    self.assertNotIn("rim", value)

    def test_one_fit_and_stereo_per_call(self):
        for mode, expected in (("face", (1, 1)), ("weak", (1, 0)), ("no_texture", (1, 1))):
            data, payload, _, _, request = scene(mode=mode)
            for fn, multiplier in ((original, 2), (survey.locate, 1)):
                with patch.object(chart_sample, "fit", wraps=chart_sample.fit) as fit, \
                     patch.object(patch_witness, "stereo", wraps=patch_witness.stereo) as stereo:
                    call(fn, data, CAM, payload, request)
                    self.assertEqual((fit.call_count, stereo.call_count),
                                     tuple(multiplier*x for x in expected))

    def test_no_stale_slot_and_order(self):
        data, payload, _, _, request = scene()
        item = survey.locate(data, CAM, payload, request)
        chosen = item["record"]
        point = np.frombuffer(payload, cloud.POINT)[chosen["ordinal"]]
        self.assertEqual(point["slot"], chosen["slot"])
        self.assertEqual(int(point["z"]), round(4*chosen["xyz_mm"][2]))
        self.assertEqual(chosen["q6"], int(data[2][tuple(reversed(chosen["uv"]))]))
        damaged = bytearray(payload)
        damaged[chosen["ordinal"]*8+7] ^= 1
        for test, reason in ((bytes(damaged), "slot_coordinate"), (payload[:-1], "xyz_length")):
            status, value = comparison(self, original, survey.locate, data, CAM, test, request)
            self.assertNotEqual(status, "ok")
            self.assertEqual(value, reason)
        # A point cannot pre-empt the second branch's earlier line checks.
        wider = dict(request, bounds=[[221, 179], [419, 301]], span=dict(request["span"], guides=[]))
        status, value = comparison(self, original, survey.locate, data, CAM, payload[:-1], wider)
        self.assertNotEqual(status, "ok")
        self.assertEqual(value, "missing_cross_edge")
        self.assertEqual(canonical(item), canonical(survey.locate(data, CAM, payload, request)))

    def test_different_optical_charts(self):
        rng = np.random.default_rng(903)
        data = scene()[0]
        successful = 0
        for k in range(36):
            theta, phi = rng.uniform(-.035, .035, 2)
            if k % 4 == 3:
                theta += .20
            basis = np.array([[np.cos(theta), -np.sin(theta)*np.cos(phi)],
                              [np.sin(theta), np.cos(theta)*np.cos(phi)],
                              [0., np.sin(phi)]])
            chart = SimpleNamespace(center=np.array([*rng.uniform(-1.8, 1.8, 2), 1000.]),
                                    scale=1000./600., basis=basis)
            # Force a real off-surface search as well. A tilted but textured
            # face can still pass all local scan tests before the angle veto.
            if k % 9 == 8:
                chart.center[0] = -480.
            half = np.array([100., 62.])+rng.uniform(-.9, .9, 2)
            cam = dict(CAM, d_cx=float(rng.uniform(-.7, .7)), fy=float(rng.uniform(596., 604.)))
            for posts in (False, True):
                with self.subTest(k=k, posts=posts):
                    status, _ = comparison(self, regular, batched, data, cam, chart, -half, half, posts)
                    successful += status == "ok"
        self.assertGreater(successful, 12)
        self.assertLess(successful, 72)

    def test_clipping_guards_and_guides(self):
        data, payload, seed, face, request = scene()
        for invalid in ([[0, 0]]*4, [[0, 5]]*3, [[15., 26.]]*4, [[float("nan"), 10.]]*4):
            status, _ = comparison(self, original_refit, chart_refresh.refit, data, CAM,
                                   dict(face, left=invalid), seed)
            self.assertNotEqual(status, "ok")
        span = request["span"]
        for edit in (dict(guides=[]), dict(guides=[(1, 0), (1, 62)]),
                     dict(origin=[1., 2., -800.]), dict(limits=[-45., 45.])):
            comparison(self, original, survey.locate, data, CAM, payload, dict(request, span=dict(span, **edit)))
        status, reason = comparison(self, original, survey.locate, data, CAM, payload,
                                    dict(request, bounds=[[300, 200], [300, 400]]))
        self.assertNotEqual(status, "ok")
        self.assertEqual(reason, "bad_search_bounds")


def compare_ms():
    """Short, interleaved micro-test. Does not include real I/O or the outer tracker."""
    data, payload, seed, face, request = scene()
    for label, ref, new, args in (
            ("face", chart_refresh.refit, chart_refresh.refit, (data, CAM, face, seed)),
            ("span", original_location, survey.locate, (data, CAM, payload, request)),
            ("primary", original_location, survey.locate, (data, CAM, payload,
                         dict(request, bounds=[[221, 179], [419, 301]])))):
        with original_edges():
            expected = canonical(ref(*args))
        times = [[], []]
        for trial in range(32):
            for k in ((0, 1) if trial % 2 == 0 else (1, 0)):
                fn = (ref, new)[k]
                with (original_edges() if k == 0 else nullcontext()):
                    start = time.perf_counter_ns()
                    result = fn(*args)
                    elapsed = (time.perf_counter_ns()-start)*1e-6
                if canonical(result) != expected:
                    raise ValueError("changed survey output")
                if trial >= 2:
                    times[k].append(elapsed)
        print(label, "30 pairs, p50/p95 ms, rows reference and candidate",
              np.percentile(times, [50, 95], axis=1).T.round(3).tolist())


if __name__ == "__main__":
    if sys.argv[1:] == ["--bench"]:
        compare_ms()
    else:
        unittest.main()
