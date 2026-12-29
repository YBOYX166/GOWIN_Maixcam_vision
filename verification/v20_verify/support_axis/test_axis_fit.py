"""Small analytic pinhole fixtures. No archive or calibrated input is needed."""
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from unittest import TestCase, main

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[2]/"software/host_pc"), str(HERE.parent/"real_rim")]
if __name__ == "__main__" and sys.platform == "win32":
    import memory_guard
    memory_guard.restrict()

import cv2
import numpy as np
from udp_contest_v9 import DTYPE
from geometry_v11 import measure
from geometry_v11.joint import lines
import axis_fit


CAM = dict(cx=320., cy=240., fx=614., fy=610., baseline_mm=29.8, d_cx=.8)


def scene():
    # The lid subtends about seven pixels at the centre. It has no Q6 at
    # all, so a full-window roof-plane fit cannot explain these images.
    pitch, yaw = np.deg2rad([8., 19.])
    up = np.array([0., -np.cos(pitch), -np.sin(pitch)])
    z = np.array([0., -np.sin(pitch), np.cos(pitch)])
    x = np.array([1., 0., 0.])
    wide = np.cos(yaw)*x+np.sin(yaw)*z
    deep = np.cos(yaw)*z-np.sin(yaw)*x
    mid = np.array([14.9, (225.-1050.*np.sin(pitch))/np.cos(pitch), 1050.])
    origin = mid-160.*wide-97.5*deep
    return origin+lines.COEFFICIENTS @ np.array([160.*up, 320.*wide, 195.*deep])


def render(v):
    axes, dims = lines.basis(v)
    pixel = np.zeros((480, 640), dtype=DTYPE)
    for eye, key in enumerate(("left", "right")):
        camera = np.array([eye*CAM["baseline_mm"], 0., 0.])
        start = axes @ (camera-v[0])
        for first in range(0, 480, 24):
            block = pixel[first:first+24]
            y, x = np.mgrid[first:first+24, :640]
            ray = np.stack(((x-CAM["cx"]+eye*CAM["d_cx"])/CAM["fx"],
                            (y-CAM["cy"])/CAM["fy"], np.ones_like(x)), axis=2)
            slope = ray @ axes.T
            with np.errstate(divide="ignore", invalid="ignore"):
                a, b = -start/slope, (dims-start)/slope
            entry = np.minimum(a, b).max(2)
            hit = (entry > 0.) & (entry < np.maximum(a, b).min(2))
            lid = hit & (entry == b[:, :, 0])
            depth = np.where(hit, entry, np.where(a[:, :, 0] > 0., a[:, :, 0], 7000.))
            wx, wy, wz = np.moveaxis(camera+depth[:, :, None]*ray, 2, 0)
            value = (111.+25.*lid+29.*np.sin(.42*wx+.14*wz)+
                     24.*np.cos(.73*wx-.12*wz)+19.*np.sin(.29*wy-.19*wx))
            block[key] = np.rint(value).astype("u1")
            if not eye:
                d = 64*(CAM["d_cx"]+CAM["fx"]*CAM["baseline_mm"]/depth)
                good = ~lid & (d > 0.) & (d < 6144.) & (depth < 5000.)
                block["disp_q"][good] = np.rint(d[good]).astype("u2")
                block["conf"][good] = 194
    rng = np.random.default_rng(234)
    frames = []
    for _ in range(8):
        copy = pixel.copy()
        for k in ("left", "right"):
            copy[k] = copy[k]+rng.integers(-1, 2, pixel.shape, dtype="i2")
            copy["raw_"+k] = copy[k]
        copy.flags.writeable = False
        frames.append(copy)
    return frames


def anchor(frames, v, scale=1.):
    up = lines.basis(v)[0][0]
    biased = v.copy()
    biased[1::2] += 4.*up
    biased[::2] -= 2.*up
    initial = measure.geometry(np.array([320., 195., 166.])*scale, biased*scale, CAM)
    data = frames[0]["disp_q"], frames[0]["conf"] > 0
    return NS(proposal=initial, chart=NS(n=up, h=225.), evidence=NS(observed=data),
              trace=dict(floor_observed=True), zones=None)


class SupportAxis(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.vertices = scene()
        cls.raw = render(cls.vertices)

    def test_two_offsets_preserve_footprint_without_any_lid_codes(self):
        base = anchor(self.raw, self.vertices)
        fit = axis_fit.estimate(self.raw, CAM, base)
        self.assertNotIn("reason", fit)
        self.assertEqual(fit["dims"][:2], base.proposal["dims"][:2])
        self.assertAlmostEqual(fit["dims"][2], 160., delta=2.)
        self.assertAlmostEqual(fit["axis_fit"]["roof_mm"], -4., delta=1.5)
        self.assertAlmostEqual(fit["axis_fit"]["foot_mm"], 2., delta=1.5)
        self.assertFalse(fit["accuracy_verified"])
        self.assertEqual(base.proposal["dims"][2], 166.)

    def test_unobserved_floor_or_missing_anchor_cannot_seed_height(self):
        base = anchor(self.raw, self.vertices)
        base.trace["floor_observed"] = False
        for seed in (None, base):
            self.assertEqual(axis_fit.estimate(self.raw, CAM, seed), {"reason":"no_measured_floor"})

    def test_uniformly_scaled_model_retains_the_same_height_ratio(self):
        ratios = []
        for scale in (1., 1.03):
            fit = axis_fit.estimate(self.raw, CAM, anchor(self.raw, self.vertices, scale))
            self.assertNotIn("reason", fit)
            ratios.append(fit["dims"][2]/fit["dims"][0])
        self.assertAlmostEqual(*ratios, delta=.001)

    def test_missing_strip_in_one_eye_leaves_other_roof_sections(self):
        data = []
        for frame in self.raw:
            sample = frame.copy()
            sample["right"][135:240, 286:330] = 105
            sample.flags.writeable = False
            data.append(sample)
        fit = axis_fit.estimate(data, CAM, anchor(data, self.vertices))
        self.assertNotIn("reason", fit)
        self.assertAlmostEqual(fit["dims"][2], 160., delta=2.)

    def test_a_blank_right_half_cannot_be_replaced_by_the_first_half(self):
        blind = self.raw[0].copy()
        blind["right"] = 105
        blind.flags.writeable = False
        data = self.raw[:4]+[blind]*4
        fit = axis_fit.estimate(data, CAM, anchor(data, self.vertices))
        self.assertIn("reason", fit)

    def test_temporal_disparity_change_vetoes_the_lid(self):
        data = self.raw[:4]
        for frame in self.raw[4:]:
            sample = frame.copy()
            sample["right"][135:240] = np.roll(frame["right"][135:240], 1, axis=1)
            sample.flags.writeable = False
            data.append(sample)
        fit = axis_fit.estimate(data, CAM, anchor(data, self.vertices))
        self.assertEqual(fit, {"reason": "lid_time"})

    def test_each_horizontal_surface_needs_its_own_evidence(self):
        for region, why in ((slice(135, 240), "lid_texture"), (slice(255, 450), "contact_texture")):
            with self.subTest(why=why):
                data = []
                for frame in self.raw:
                    sample = frame.copy()
                    for eye in ("left", "right"):
                        sample[eye][region] = 105
                    sample.flags.writeable = False
                    data.append(sample)
                self.assertEqual(axis_fit.estimate(data, CAM, anchor(data, self.vertices)),
                                 {"reason": why})

    def test_no_native_wall_reference_fails_closed(self):
        base = anchor(self.raw, self.vertices)
        q, mask = base.evidence.observed
        base.evidence.observed = q, np.zeros_like(mask)
        self.assertEqual(axis_fit.estimate(self.raw, CAM, base), {"reason": "no_adjacent_wall"})


if __name__ == "__main__":
    cv2.setNumThreads(1)
    run = main(exit=False)
    if sys.platform == "win32":
        print(memory_guard.peak())
    sys.exit(not run.result.wasSuccessful())
