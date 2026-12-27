"""Offline positive audit and negative release controls. Never call a device."""
from hashlib import sha256
from ipaddress import IPv4Address
from struct import pack
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zlib import crc32

from scenes import np, obs, wire
from geometry_v11.v20.calibration import bind_verified, field, inspect_candidate, review, warp


class Installation(unittest.TestCase):
    def setUp(self):
        self.peer = ("192.0.2.1", 52010)
        g = np.stack([16*warp.X, 16*warp.Y]*2, axis=2).astype("<i2").tobytes()
        self.data = dict(schema=obs.VERSION, simulated=False, calib_id=0, registered=False,
                         raw_epoch=1, swap=False, sensor_mode=0, peer=self.peer,
                         hardware=dict(GRID_CRC=crc32(g)),
                         warp=dict(grid_crc32=crc32(g), grid_sha256=sha256(g).hexdigest()))
        self.receipt = review.Receipt(obs.json_bytes(dict(candidate=self.data,
                                       validation=dict(heldout=4))), g)
        self.record = dict(profile="candidate", installed=True, fault=False, sensor_mode=0,
                           swap=False, cfg_epoch=1, calib_id=0, build_id=0x9292,
                           measured_crc32=crc32(g), node_bytes=len(g), acked_chunks=30,
                           source_ip=self.peer[0], port=self.peer[1])
        self.reply = bytes(44)
        self.args = dict(expected_build_id=0x9292, review_sha256=self.receipt.digest)
        # Isolate installation semantics from the independent OHC4 verifier.
        control = SimpleNamespace(grid_reply=lambda data: self.record.copy())
        self.stub = patch.object(field, "codec", return_value=control)
        self.stub.start()
        self.addCleanup(self.stub.stop)

    def check(self):
        return inspect_candidate(self.receipt, self.reply, expected_epoch=1, **self.args)

    def test_candidate_never_authorizes_a_camera(self):
        decision = self.check()
        self.assertFalse(decision["registered"] or decision["can_publish"])
        self.assertNotIn("camera", decision)
        with self.assertRaises(TypeError):
            decision["registered"] = True

    def test_wire_grid_ack_crc_mode_and_metric(self):
        self.stub.stop()
        def reply(profile, ident):
            body = pack(">4sBBBBIIIIIIII", b"OHG4", 1, 0, profile, 1, 0x9292, 1,
                        ident, crc32(self.receipt.grid), warp.NODE_BYTES, 30,
                        int(IPv4Address(self.peer[0])), self.peer[1])
            return body + crc32(body).to_bytes(4, "big")
        self.reply = reply(3, 0)
        self.assertFalse(self.check()["can_publish"])
        self.reply = self.reply[:-1] + bytes([self.reply[-1] ^ 1])
        with self.assertRaisesRegex(ValueError, "CRC"):
            self.check()
        self.reply = reply(2, 0x12345678)
        with self.assertRaisesRegex(ValueError, "grid_status_profile"):
            self.check()
        profile = wire.Profile(0x12345678, 1, 6, False, self.peer)
        with self.assertRaisesRegex(ValueError, "physical_review_required"):
            bind_verified(profile, self.receipt, self.reply, **self.args)

    def test_all_report_fields_bound(self):
        errors = dict(profile="raw", installed=False, fault=True, sensor_mode=1, swap=True,
                      cfg_epoch=2, calib_id=0x7f200021, build_id=0x9291, measured_crc32=0,
                      node_bytes=29807, acked_chunks=29, source_ip="192.0.2.2", port=52011)
        for key, value in errors.items():
            with self.subTest(key=key), patch.dict(self.record, {key: value}):
                with self.assertRaisesRegex(ValueError, "grid_status_" + key):
                    self.check()
        with patch.dict(self.record, installed=1):
            with self.assertRaisesRegex(ValueError, "grid_status_installed"):
                self.check()
        with patch.dict(self.args, expected_build_id=0):
            with self.assertRaisesRegex(ValueError, "build_id"):
                self.check()

    def test_no_bypass_of_physical_review(self):
        for ident, reason in ((0x7f200021, "diagnostic"), (0x12345678, "physical_review_required")):
            profile = wire.Profile(ident, 1, 6, False, self.peer)
            with patch.dict(self.record, profile="metric", calib_id=ident):
                with self.assertRaisesRegex(ValueError, reason):
                    bind_verified(profile, self.receipt, self.reply, **self.args)
        with self.assertRaisesRegex(ValueError, "metric_profile_required"):
            bind_verified(wire.RawProfile(0, 1, 6, False, self.peer), self.receipt,
                          self.reply, **self.args)

    def test_simulation_crc_and_grid_guards(self):
        with patch.dict(self.args, review_sha256="0"*64):
            with self.assertRaisesRegex(ValueError, "review_sha256"):
                self.check()
        body, g = self.receipt.body, self.receipt.grid
        self.receipt = review.Receipt(body, b"\x01"+g[1:])
        with self.assertRaisesRegex(ValueError, "grid_receipt_bytes"):
            self.check()
        self.receipt = review.Receipt(body.replace(b'"simulated":false', b'"simulated":true'), g)
        self.args["review_sha256"] = self.receipt.digest
        with self.assertRaisesRegex(ValueError, "invalid_physical_candidate"):
            self.check()
        self.reply = b""
        with self.assertRaisesRegex(ValueError, "grid_reply_length"):
            self.check()


if __name__ == "__main__":
    unittest.main(verbosity=2)
