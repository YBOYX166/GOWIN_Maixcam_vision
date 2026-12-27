"""Synthetic byte-precise E99 controls. Nothing in this test opens a receiver."""
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zlib

from osc9_fixture import CODE, DT, FORM, fixture, group, inputs, packets, decode, wire, xyz
import osc9_registry as reg
from osc9_native import N, SIZE, Validator, chronology, follows, stamp
from osc9_store import Writer, audit, config, native_views, STEPS, FILES, seal
from capture_osc9 import Tap


def plan():
    return config("synthetic01", 1000, 420, 952, (343, 230, 180),
                  (344, 231, 180), "normal", "textured_carton", FORM["fit_sha256"])


def change(rows, i, **values):
    return [dict(f, **values) if j == i else f for j, f in enumerate(rows)]


def error(blob, idx):
    return blob[:idx]+bytes([blob[idx]^1])+blob[idx+1:]


class Registration(unittest.TestCase):
    def test_reserved_id_cannot_be_station(self):
        cam, g, b, proof = inputs()
        with self.assertRaisesRegex(ValueError, "E99"):
            reg.qualify(cam, g, b, proof, FORM, "active_optical")

    def test_proof_required(self):
        # Exercise the pure registration gates; no live station is created.
        cam, g, b, proof = inputs()
        cam.wire = replace(cam.wire, calib_id=0x17012345)
        b["wire_id"] = cam.wire.calib_id
        for invalid in ({"matched": 0}, {"hardware_errors":{"fault":1}}, {"rate":{"sensor_hz":30}},
                        {"sensor":{"capture_class":30}}, {"hardware_matches":False}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                reg.qualify(cam, g, b, dict(proof, **invalid), FORM, "active_optical")
        with self.assertRaisesRegex(ValueError, "OSC9"):
            reg.qualify(cam, g, dict(b, transport="OSR3"), proof, FORM, "active_station")
        with self.assertRaisesRegex(ValueError, "投影"):
            reg.qualify(cam, g, b, proof, dict(FORM, baseline_mm=29.), "active_optical")
        with self.assertRaisesRegex(ValueError, "格网"):
            reg.qualify(cam, error(g,4), b, proof, FORM, "active_optical")
        cam.capture_class = None
        with self.assertRaisesRegex(ValueError, "E99"):
            reg.qualify(cam, g, b, proof, FORM, "active_optical")

    def test_no_station_no_adapter_query(self):
        with tempfile.TemporaryDirectory() as d, patch.object(reg, "RESULTS", Path(d).resolve()), \
                patch.object(reg, "endpoint", side_effect=AssertionError("would probe NIC")):
            with self.assertRaisesRegex(ValueError, "下载记录"):
                reg.registered()

    def test_last_attempt_not_last_success(self):
        import os
        with tempfile.TemporaryDirectory() as d:
            base = Path(d).resolve()
            first = base/"wired_fake"
            first.mkdir()
            for name in ("load.tcl", "result.txt"):
                (first/name).touch()
                os.utime(first/name, (200000,200000))
            self.assertEqual(reg.latest(base)[0], first.name)
            other = base/"trial19_fake"
            other.mkdir()
            (other/"load.tcl").touch()
            with self.assertRaises(FileNotFoundError):
                reg.latest(base)

    def test_endpoint_literal(self):
        src = b"48'h001122334455,48'h1234,160'h"+(b"00"*16)+b"c0a84d01,"
        reg.bound_endpoint(src, "192.168.77.1", "00-11-22-33-44-55")
        with self.assertRaises(ValueError):
            reg.bound_endpoint(src, "192.168.77.1", "00-11-22-33-44-56")


class Exposures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.station = fixture()
        cls.g = group(cls.station, 0)
        cls.tested = Validator(cls.station)

    def test_trigger_discards_old_and_surplus(self):
        tap = Tap()
        tap.rx = SimpleNamespace(epoch=(0,0))
        tap(self.g[0])
        tap.arm(4.)
        tap(dict(self.g[0], seconds=4.05))
        for f in self.g+[self.g[0]]:
            tap(f)
        out = tap.take()
        self.assertEqual([f["frame_id"] for f in out], [f["frame_id"] for f in self.g])
        self.assertEqual(len(out), N)
        tap.arm(4.)
        tap(self.g[0])
        with self.assertRaises(ValueError):
            tap.take()

    def test_contiguous_dual_wrap_required(self):
        chronology(self.g, self.station.geom)
        for bad in (self.g[:-1], change(self.g, 2, generation=12), change(self.g, 3, relay=(0,1)),
                    change(self.g, 4, frame_id=100), change(self.g, 5, cfg_epoch=98),
                    change(self.g, 6, seconds=.1),
                    change(self.g, 2, certificate=dict(self.g[2]["certificate"], line_r=1333))):
            with self.assertRaises(ValueError):
                chronology(bad, self.station.geom)
        for t in (round(.02335*wire.CLOCK), round(.02425*wire.CLOCK), 900000, 650000):
            sequence = [dict(f, certificate=dict(f["certificate"], tick=i*t)) for i, f in enumerate(self.g)]
            with self.assertRaises(ValueError):
                chronology(sequence, self.station.geom)
        with self.assertRaises(ValueError):
            follows(stamp(self.g[7]), stamp(self.g[0]))
        with self.assertRaises(ValueError):
            follows(stamp(self.g[0]), dict(stamp(self.g[7]), host=900.))

    def test_station_and_receipts(self):
        f = self.g[0]
        for invalid in (dict(calib_id=12), dict(flags=0), dict(frac=4), dict(dline=22),
                        dict(certificate=dict(f["certificate"], excluded=77)), dict(xyz_crc=0),
                        dict(xyz8=error(f["xyz8"],20)), dict(xyz_count=-1)):
            with self.subTest(fields=list(invalid)), self.assertRaises(ValueError):
                self.tested.inspect(change(self.g, 0, **invalid))

    def test_repeated_single_eye(self):
        with self.assertRaisesRegex(ValueError, "曝光"):
            self.tested.inspect(change(self.g, 1, raw_left=self.g[0]["raw_left"]))
        with self.assertRaisesRegex(ValueError, "曝光"):
            self.tested.inspect(change(self.g, 2, raw_right=self.g[2]["raw_left"]))

    def test_motion_and_light(self):
        f = self.g[0]
        moved = f["raw_left"].copy()
        moved[207:240,300:341] = 255
        with self.assertRaisesRegex(ValueError, "移动|静止|不稳定"):
            self.tested.inspect(change(self.g, 0, raw_left=moved))
        with self.assertRaisesRegex(ValueError, "过暗"):
            self.tested.inspect([dict(t, raw_right=t["raw_right"]//12) for t in self.g])

    def test_faulty_datagrams(self):
        for fail in ("absent", "q_crc", "xyz"):
            def data():
                for i,b in enumerate(packets(self.station.geom, 1, 0)):
                    if i == 4:
                        if fail == "absent":
                            continue
                        b = error(b, 100 if fail == "q_crc" else 32)
                    yield b
            with self.subTest(fault=fail), self.assertRaises(ValueError):
                decode(xyz.TrialDecoder(self.station.geom.wire), data(), 14.)

    def test_resealed_payload(self):
        base = self.tested.inspect(self.g)
        for offset in (2, 4):
            images, rows = list(base.images), deepcopy(base.rows)
            images[0] = error(images[0], 7*100000+offset)
            rows[0]["raw_sha256"] = reg.digest(images[0])
            rows[0]["packet"]["crc32"] = zlib.crc32(images[0])
            with self.assertRaisesRegex(ValueError, "校正|nearest"):
                self.tested.replay(rows, images)
        rows = deepcopy(base.rows)
        rows[0]["side_sha256"] = "1"*64
        with self.assertRaisesRegex(ValueError, "XYZ8"):
            self.tested.replay(rows, base.images)


class Archive(unittest.TestCase):
    def test_complete_quartet_and_tamper(self):
        s = fixture()
        with tempfile.TemporaryDirectory() as path:
            dest = Path(path).resolve()
            w = Writer(dest, s, plan())
            with self.assertRaises(ValueError):
                w.finish()
            for i, yaw in enumerate((None, 15., 40., 65.)):
                obs = w.candidate(group(s, i))
                if i == 2:
                    for bad in (0., -40., 20.):
                        with self.assertRaises(ValueError):
                            w.save(obs, bad)
                w.save(obs, yaw)
                del obs
            with self.assertRaises(ValueError):
                native_views(w.root, s)
            result = w.finish()
            self.assertEqual(len(result["seen"]), 64)
            self.assertEqual(len(list(w.root.rglob("*.osc9"))), 32)
            self.assertEqual(sum(p.stat().st_size for p in w.root.rglob("*.osc9")), SIZE*32)
            views = native_views(w.root, s)
            self.assertEqual(tuple(map(len, views)), (8,8,8,8))
            a = views[2][1]
            self.assertFalse(a.flags.writeable)
            self.assertEqual(a.dtype, wire.DTYPE)
            self.assertEqual(a["disp_q"][0,:4].tolist(), [65535,0,CODE,CODE])
            self.assertEqual(a["conf"][0,:4].tolist(), [0,0,18,2])
            del views, a
            with self.assertRaises(ValueError):
                native_views(w.root, replace(s, tag=dict(s.tag, scope=reg.LIVE)))
            with self.assertRaises(ValueError):
                native_views(w.root, replace(s, tag=dict(s.tag, fit="0"*64)))
            orphan = w.root/"unexpected"
            orphan.touch()
            with self.assertRaises(ValueError):
                native_views(w.root, s)
            orphan.unlink()
            sample = w.root/STEPS[0]/FILES[3]
            blob = sample.read_bytes()
            sample.write_bytes(error(blob, 6))
            with self.assertRaisesRegex(ValueError, "摘要"):
                native_views(w.root, s)
            sample.write_bytes(blob)
            # Even with an updated top-level seal, changing the pose sign is not legal.
            receipt = w.root/STEPS[3]/"frames.json"
            row = json.loads(receipt.read_bytes())
            row["yaw_degrees"] = -65.
            receipt.write_bytes(reg.canonical(row))
            last = reg.digest(receipt.read_bytes())
            (w.root/"complete.json").write_bytes(reg.canonical(seal(w.root,last)))
            with self.assertRaisesRegex(ValueError, "同方向"):
                audit(w.root, s)
        print("Synthetic OSC9 only: 4 x 8 x 1,600 = 51,200 packets,"
              f" {32*SIZE:,} native bytes, 64 unique eyes, no real acquisition.")


if __name__ == "__main__":
    unittest.main(verbosity=2)
