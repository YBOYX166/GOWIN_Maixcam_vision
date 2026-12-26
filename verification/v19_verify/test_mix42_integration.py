"""Fail-closed MIX42 qualification and station-profile tests, no physical access."""
from contextlib import ExitStack
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import qualification_mix42 as q
import camera_policy as camera
import board19_mix42_gate as gate
import mix42_sta as sta
import station_profile
import selection

RUN = "mix42_20990102_123456_123456_s1"
TRIAL = "trial19_20990102_123456_321"
BRIDGE = "osr3_host_20990102_121213_121212.json"
NAME = "proof19_20990102_123457_654321"


def save(f, record):
    f.write_text(json.dumps(record, allow_nan=False), encoding="ascii")
    return q.sha(f)


class Integration(unittest.TestCase):
    def test_transfer_is_not_a_full_frame_proof(self):
        common = dict(run=RUN, source="a", tools="b", firmware="OSR3_DIM42", protocol="OSR3",
                      physical=False, synthetic=True, hardware=False, low_light_measured=False,
                      new_full_exposures=0, receipt="unit")
        short = dict(common, top=dict(states=84, clock_edges=196, exposure_handovers=6, vts_preemptions=1),
                     elaboration=dict(rtl=61, stubs=gate.base.STUBS))
        seam = dict(common, version=5, external_pass=None, summary=gate.VALID, cases=[{}]*4,
                    elaboration=dict(rtl=60, staged=61, interface="stereo_vision_top.v", top="mix42_transit"))
        def check(case):
            return gate.crossing(Path(RUN), "a", "b", short, case)
        self.assertTrue(check(seam)["vision_black_box_in_transit"])
        for key in gate.VALID:
            changed = deepcopy(seam)
            changed["summary"][key] -= 1
            with self.subTest(key=key), self.assertRaises(ValueError):
                check(changed)
        for key, value in (("external_pass", True), ("source", "q"), ("firmware", "OSR2_DIM42"),
                           ("new_full_exposures", 10), ("low_light_measured", True)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                check(dict(seam, **{key:value}))

    def test_both_camera_blocks_mapped_once(self):
        meter = "| + meter(exposure_meter_v10) | 14|2|0|0|0|"
        init = "| + u_init(ov5640_dual_init_sync) | 29|7|0|0|0|"
        self.assertEqual(len(sta.controllers(meter+"\n"+init)), 2)
        for s in ("", meter, meter+"\n"+meter+"\n"+init, meter+"\n"+init.replace("29", "0"),
                  meter.replace("|2|0", "|2|1")+"\n"+init):
            with self.assertRaises(ValueError):
                sta.controllers(s)


class Station(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.tmp = Path(self.stack.enter_context(TemporaryDirectory())).resolve(strict=True)
        self.root = self.tmp/RUN
        self.cert = self.tmp/("board19_mix42_receipts_"+RUN[6:])
        self.cert.mkdir()
        self.bit = self.root/q.BIT
        self.bit.parent.mkdir(parents=True)
        self.bit.write_bytes(b"not-a-bitstream")
        self.stack.enter_context(patch.object(q, "OUT", self.tmp))
        self.stack.enter_context(patch.multiple(selection, OUT=self.tmp, RESULTS=self.tmp,
                                                ACTIVE=self.tmp/"active_station.json"))
        self.binding = dict(run=RUN, wired=TRIAL, epoch=99, transport="OSR3", capture_class=42,
                            host_bridge=BRIDGE, witness=save(self.tmp/BRIDGE, {}),
                            dim_camera=camera.mix_identity())
        self.reader = dict(transport="OSR3", native=dict(mode="iocp", variant="ready3"))
        self.host = dict(bridge=BRIDGE, witness=self.binding["witness"], reader=self.reader)
        self.host_proof = self.stack.enter_context(patch.object(camera, "host_proof", return_value=self.host))
        self.start = dict(receiver=deepcopy(self.reader), reader="iocp", binding=self.binding)
        self.optics = dict(wire_id=1, grid="unit", profile="unit")
        self.assembly = dict(run=RUN, firmware=camera.FIRMWARE, receiver_mode="OSR3", version=5,
                             seed=1, guard42=True, dim42=True, bank42=True, gain_q4=[248,372],
                             max_exposure_q4=15680, external_pass=None, calibration_epoch=99,
                             xyz_slots=12792, slot_ticks=2592, high_water=26, packet_count=1067,
                             samples=288, tail_samples=192, raw_pixel_crc_stride=7)
        self.proof = dict(run=RUN, bit=str(self.bit), sha=q.sha(self.bit),
                          inputs=save(self.cert/"inputs.json", {}))
        self.restore()

    def restore(self, **changes):
        body = dict(self.assembly, **changes)
        a = save(self.root/"assembly.json", body)
        self.proof["receipt"] = save(self.cert/"qualification.json", dict(
            gate.SCOPE, run=RUN, bit=q.BIT.as_posix(), inputs=self.proof["inputs"],
            sha=self.proof["sha"], source=a, sta=dict(internal_pass=True)))

    def test_sensor_and_transport_are_both_required(self):
        def admit():
            return q.assemble(self.proof, self.optics, self.host)
        ok = admit()
        self.assertEqual(ok["transport"], "OSR3")
        self.assertEqual(ok["dim_camera"]["firmware"], "OSR3_DIM42")
        for k, v in (("packet_count", 1280), ("seed", 2), ("max_exposure_q4", 15681),
                     ("gain_q4", [248,373]), ("guard42", False), ("receiver_mode", "OSR2"),
                     ("calibration_epoch", 98), ("tail_samples", 193), ("external_pass", True)):
            self.restore(**{k:v})
            with self.subTest(field=k), self.assertRaises(ValueError):
                admit()
        self.restore()
        self.bit.write_bytes(b"changed")
        with self.assertRaises(ValueError):
            admit()

    def test_metadata_cannot_select_extended_gain(self):
        def resolve(enhanced=None):
            return station_profile.resolve(self.binding, self.start, enhanced)
        self.assertTrue(resolve().enhanced)
        self.assertFalse(resolve(False).enhanced)
        for k, v in (("witness", "d"*64), ("host_bridge", "wrong"), ("dim_camera", {}),
                     ("capture_class", 30), ("transport", "OSR2"), ("epoch", 98),
                     ("run", RUN[:-1]+"3")):
            for switch in (None, True, False):
                with self.subTest(key=k, enhanced=switch), patch.dict(self.binding, {k:v}), self.assertRaises(ValueError):
                    resolve(switch)
        with patch.dict(self.start["receiver"]["native"], variant="ready2"), self.assertRaises(ValueError):
            resolve(False)

    def test_selection_and_later_download(self):
        d = self.tmp/NAME
        d.mkdir()
        (self.tmp/TRIAL).mkdir()
        done = self.tmp/TRIAL/"result.txt"
        done.touch()
        save(d/"summary.json", dict(binding=self.binding, hardware_matches=True, rate=dict(delivered_hz=42.0),
             matched=123, validated=123, hardware_errors={}, accuracy_verified=False))
        save(d/"start.json", self.start)
        entry = selection.data(NAME)
        save(selection.ACTIVE, entry)
        self.assertTrue(selection.profile_for(entry).enhanced)
        self.assertEqual(entry["bridge"], BRIDGE)
        (self.tmp/BRIDGE).write_bytes(b"stale")
        with self.assertRaises(ValueError):
            selection.profile_for(entry)
        save(self.tmp/BRIDGE, {})
        later = self.tmp/(TRIAL[:-1]+"2")
        later.mkdir()
        marker = later/"load.tcl"
        marker.touch()
        import os
        time = done.stat().st_mtime+1.
        os.utime(marker, (time,time))
        with self.assertRaises(ValueError):
            selection.profile_for(entry, False)

    def test_changing_host_rejected_between_checks(self):
        self.host_proof.side_effect = [self.host, dict(self.host, witness="f"*64)]
        with patch.object(q, "signature", return_value=self.proof), patch.object(q.old.legacy, "locked", return_value={}), \
                patch.object(q.old.legacy, "timing", return_value=None), self.assertRaises(ValueError):
            q.preflight(RUN, BRIDGE)


if __name__ == "__main__":
    unittest.main()
