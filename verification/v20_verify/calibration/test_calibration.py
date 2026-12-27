"""Native optics, false associations and explicit capture control. All data are synthetic."""
from dataclasses import replace
from ipaddress import IPv4Address
import json
from unittest.mock import patch
import unittest
from zlib import crc32

import scenes
from scenes import cv2, np, obs, wire
from geometry_v11.v20.calibration import field, optics, review, warp


def response(op, binding, *, session=None, flags=23, counts=(0, 0), batches=9, code=0):
    c = field.codec()
    data = c.REPLY.pack(b"OHA4", c.OPS[op], code, 1, flags,
        binding.session_id if session is None else session, 1, 0, int(IPv4Address(binding.peer[0])),
        binding.peer[1], 0, 0, *counts, 0, 8, batches)
    return data + crc32(data).to_bytes(4, "big")


class Port:
    def __init__(self, *answers):
        self.written = []
        self.answers = iter(answers)

    def write(self, request):
        self.written.append(request)
        self.data = next(self.answers)

    def read(self, n):
        n = min(n, 7)
        out, self.data = self.data[:n], self.data[n:]
        return out


class Calibration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(1)
        cls.burst, cls.profile = scenes.burst(2)
        cls.row = obs.consume_raw(cls.burst, cls.profile)

    def test_round_trip_and_commitment(self):
        packed = obs.encode(self.row, scenes.CARD, "unit", 5, simulated=True)
        self.assertLess(len(packed), 8192)
        self.assertEqual(obs.decode(packed, scenes.CARD, "unit", 5, simulated=True), self.row)
        for slot, sim in ((4, True), (5, False)):
            with self.assertRaisesRegex(ValueError, "invalid_observation_seal"):
                obs.decode(packed, scenes.CARD, "unit", slot, simulated=sim)
        with self.assertRaisesRegex(ValueError, "card_scale"):
            obs.Card(240., 142.)
        self.assertEqual(self.row.seq[4], 0)
        self.assertEqual(self.row.sensor_mode, 0)

    def test_distinct_poses_and_modes(self):
        self.row.validate()
        with self.assertRaisesRegex(ValueError, "reused_observation"):
            obs.unique([self.row], self.row)
        seen = replace(self.row, session=100, eyes=tuple(f"{i:064x}" for i in range(16)))
        with self.assertRaisesRegex(ValueError, "repeat_pose"):
            obs.unique([self.row], seen)
        for mode in (1, 2):
            period = obs.PERIODS[mode]
            line = round(period/750.)
            another = replace(seen, ticks=tuple(round(i*period) for i in range(8)),
                              line_l=(line,)*8, line_r=(line,)*8)
            self.assertEqual(another.sensor_mode, mode)
            with self.assertRaisesRegex(ValueError, "mixed_rig"):
                obs.unique([self.row], another)
        with self.assertRaisesRegex(ValueError, "pose_coverage"):
            optics.coverage([self.row]*16)

    def test_reject_clock_and_eye_tampering(self):
        checks = (("replayed_eye", replace(self.row, eyes=(self.row.eyes[0],)*16)),
                  ("raw_cadence", replace(self.row, ticks=(2,)*8)),
                  ("line_cadence", replace(self.row, line_l=(980,)*8, line_r=(980,)*8)),
                  ("skew", replace(self.row, phases=(2200,)*8)),
                  ("moving_target", replace(self.row, jitter_p95=1.5)),
                  ("eye_order", replace(self.row, grid=self.row.grid[::-1])))
        for code, record in checks:
            with self.subTest(code=code), self.assertRaisesRegex(ValueError, code):
                record.validate()
        a = self.burst[0]
        for test, reason in ((replace(a, crc=a.crc ^ 1), "frame_crc"),
                             (replace(a, raw_left=a.raw_right), "raw_fields"),
                             (replace(a, raw_left=a.raw_left[:480, :640]), "native_raw_layout")):
            with self.assertRaisesRegex(ValueError, reason):
                obs.consume_raw([test, *self.burst[1:]], self.profile)
        with self.assertRaisesRegex(ValueError, "session"):
            obs.consume_raw(self.burst, scenes.binding(5))

    def test_orientation_requires_real_asymmetry(self):
        image = self.burst[0].raw_left
        for code in (-1, 0, 1):
            with self.assertRaisesRegex(ValueError, "mirrored_marker"):
                obs._detect(cv2.flip(image, code), None)
        unmarked = np.rint(scenes.render(2, 0, marked=False)).astype("u1")
        with self.assertRaisesRegex(ValueError, "mirrored_marker"):
            obs._detect(unmarked, self.row.points[0])
        swapped = self.row.points[0].reshape(6, 9, 2)[:, ::-1]
        with self.assertRaisesRegex(ValueError, "landscape_pitch"):
            obs.canonical(swapped, allow_reverse=False)

    def test_no_vga_promotion(self):
        image = self.burst[0].raw_right
        obs.reject_vga_resize(image)
        for source in ((640, 480), (640, 360)):
            vga = cv2.resize(image, source)
            for alg in (cv2.INTER_NEAREST, cv2.INTER_LINEAR, cv2.INTER_CUBIC,
                        cv2.INTER_AREA, cv2.INTER_LANCZOS4):
                upscale = cv2.resize(vga, obs.SIZE, interpolation=alg)
                with self.subTest(source=source, alg=alg), self.assertRaisesRegex(ValueError, "resampled"):
                    obs.reject_vga_resize(upscale)

    def test_sealed_full_frame(self):
        with self.assertRaisesRegex(ValueError, "eight_raw_pairs"):
            obs.consume_raw(self.burst[:-1], self.profile)
        with self.assertRaisesRegex(ValueError, "replayed_eye"):
            obs.consume_raw([*self.burst[:7], replace(self.burst[6], first_s=self.burst[7].first_s,
                            complete_s=self.burst[7].complete_s)], self.profile)

    def test_q4_envelope_and_epoch(self):
        nodes = np.stack([warp.X*16, warp.Y*16-192, warp.X*16+10, warp.Y*16+191],
                         axis=2).astype("<i2")
        self.assertEqual(warp.parse(nodes.tobytes())[1], [-192, 191])
        packets = warp.datagrams(nodes.tobytes(), 1)
        self.assertEqual([len(p) for p in packets], [1034]*29 + [122])
        with self.assertRaisesRegex(ValueError, "epoch_alias"):
            warp.datagrams(nodes.tobytes(), 257)
        for coord, delta in ((1,-1), (3,1)):
            bad = nodes.copy()
            bad[-1, -1, coord] += delta
            with self.assertRaisesRegex(ValueError, "warp32_vertical_range"):
                warp.parse(bad.tobytes())
        with self.assertRaisesRegex(ValueError, "wrong_grid_bytes"):
            warp.parse(bytes(41*31*8))

    def test_experimental_profile_never_production(self):
        g = np.stack([warp.X*16, warp.Y*16, warp.X*16, warp.Y*16], axis=2).astype("<i2").tobytes()
        for code in (*review.DIAGNOSTIC_IDS, 0x7f200751):
            p = wire.Profile(code, 1, 1, False) if code else self.profile
            with self.assertRaisesRegex(ValueError, "diagnostic"):
                review.bind(p, None, installed_crc32=crc32(g))
        profile = wire.Profile(0x12345678, 1, 1, False)
        for simulated, expected in ((True, "untrusted_calibration"), (False, "physical_review_required")):
            metadata = dict(candidate=dict(simulated=simulated, schema=obs.VERSION, swap=False,
                peer=profile.peer, hardware=dict(GRID_CRC=crc32(g)),
                warp=dict(grid_sha256=review._digest(g))))
            fake = review.Receipt(obs.json_bytes(metadata), g)
            for crc, why in ((crc32(g), expected), (crc32(g)^1, "installation_crc")):
                with self.assertRaisesRegex(ValueError, why):
                    review.bind(profile, fake, installed_crc32=crc)

    def test_no_automatic_capture(self):
        with patch("builtins.input", return_value=""), patch.object(field, "_acquire") as acquire:
            field.collect("never_capture_example", scenes.CARD, local_ip="192.168.77.1",
                          board_ip="192.168.77.2", port_name="COM9", swap=False, count=20)
        acquire.assert_not_called()

    def test_training_feedback_never_uses_held_corners(self):
        self.assertIn("暂无", field.survey(()))
        four = (self.row,) * 4
        self.assertEqual(field.survey(four), field.survey(four + (None,)))
        self.assertEqual(field.survey(four).count("1/9"), 2)

    def test_exactly_one_request_and_done(self):
        p = self.profile
        status = response("status", p, session=0)
        ack = response("raw", p, flags=30)
        done = response("status", p, flags=87, counts=(8, 8), batches=10)
        serial = Port(status, ack, done)
        self.assertIs(field.request_burst(serial, p, lambda: self.burst), self.burst)
        c = field.codec()
        self.assertEqual(serial.written, [c.request(0, "status"), c.request(p.session_id),
                                         c.request(0, "status")])
        faults = ((status[:-1]+bytes([status[-1]^1]), ack, done),
                  (status, response("raw", p, code=5), done),
                  (status, ack, response("status", p, flags=87, counts=(8, 7), batches=10)),
                  (status, ack, response("status", p, flags=87, counts=(8, 8), batches=11)))
        for faulty in faults:
            port = Port(*faulty)
            with self.assertRaises(ValueError):
                field.request_burst(port, p, lambda: self.burst)
            self.assertLessEqual(port.written.count(c.request(p.session_id)), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
