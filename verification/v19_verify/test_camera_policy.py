"""Synthetic MIX42 admission, serial and cadence tests. No device, DLL or receipts."""
import binascii
from contextlib import ExitStack
from copy import deepcopy
import os
from pathlib import Path
import struct
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"
    if os.name == "nt":
        import ctypes as ct

        class Memory(ct.Structure):
            _fields_ = [("size", ct.c_uint32), ("load", ct.c_uint32), ("memory", ct.c_uint64*7)]
        mem = Memory()
        mem.size = ct.sizeof(mem)
        api = ct.windll.kernel32
        if (not api.GlobalMemoryStatusEx(ct.byref(mem)) or mem.memory[1] <= 1.25*2**30
                or mem.memory[3] <= 3*2**30):
            raise SystemExit("deferred: insufficient free memory")
        api.GetCurrentProcess.restype = ct.c_void_p
        api.SetProcessAffinityMask.argtypes = [ct.c_void_p, ct.c_size_t]
        api.SetPriorityClass.argtypes = [ct.c_void_p, ct.c_uint32]
        p = api.GetCurrentProcess()
        if not api.SetProcessAffinityMask(p, 1 << 4) or not api.SetPriorityClass(p, 0x4000):
            raise SystemExit("deferred: could not select CPU4 at low priority")

import camera_policy as policy
import dim_receiver as old
from geometry_v11 import v19


STAMP = "20990101_010203_123456"
BRIDGE = "osr3_host_"+STAMP+".json"
RUN = "mix42_"+STAMP+"_s1"
HASH = "b"*64


def c1(gain=372, exposure=15680, lock=3, flag=0xc1):
    raw = struct.pack("<HII", 0x4da5, 37, exposure | (gain << 20) | (lock << 30))
    raw += (struct.pack("<HHBB", 9111, 8123, 0, 1)+bytes(4)+b"\x95"
            if flag == 0xc1 else bytes(11))
    raw += bytes([flag])
    return raw+struct.pack("<H", binascii.crc_hqx(raw, 0xffff))


class Policy(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        # No real bridge path resolution, handoff replay or receiver startup.
        # Only the source digests reference actual files.
        here = Path(__file__).resolve().parent
        source = here.parents[1]/"software/host_pc/geometry_v11/v19/osr3_live.py"
        self.reader = dict(native=dict(mode="iocp", variant="ready3"),
                           worker=policy.sha(source), transport="OSR3")
        self.rtl = dict(committed=1, received=1067, fcs=1098, mac_frames=1098, checked_fast=1065,
                        raw_bytes=2150400, xyz_slots=12792, checked_partial=2, rejected_partial=2,
                        skipped_frame_ids=1, payload_bytes=1519408, synthetic=True, physical=False,
                        reversed_complete=True, missing_one_refused=True, different_map_refused=True,
                        program=policy.sha(here/"osr3_bridge.py"))
        self.inspect = Mock(return_value=(self.rtl, deepcopy(self.reader)))
        self.versions = Mock(return_value=self.reader)
        self.stats = Mock(return_value=dict(min=1306, max=1306))
        stack.enter_context(patch.dict(sys.modules, {
            "osr3_handoff": SimpleNamespace(inspect=self.inspect),
            "live_binding": SimpleNamespace(stats=self.stats)}))
        stack.enter_context(patch.object(v19, "osr3_live", create=True,
            new=SimpleNamespace(__file__=str(source), versions=self.versions)))
        actual = policy.sha
        self.seal = Mock(return_value=HASH)
        stack.enter_context(patch.object(policy, "path", side_effect=lambda n: n))
        stack.enter_context(patch.object(policy, "sha",
            side_effect=lambda p: self.seal() if p == BRIDGE else actual(p)))
        self.binding = dict(run=RUN, epoch=99, capture_class=42, transport="OSR3",
                            dim_camera=policy.mix_identity(), host_bridge=BRIDGE, witness=HASH)

    def test_host_is_verified_with_original_name(self):
        host = policy.host_proof(RUN, BRIDGE, replay=True)
        self.assertEqual((host["reader"], host["bridge"], host["witness"]),
                         (self.reader, BRIDGE, HASH))
        self.inspect.assert_called_once_with(BRIDGE, replay=True)
        self.versions.assert_called_once_with("iocp", "OSR3")
        self.assertTrue(policy.enabled(self.binding))
        self.inspect.assert_called_with(BRIDGE, replay=False)
        self.assertEqual(policy.identity(self.binding), self.binding["dim_camera"])
        self.assertEqual(policy.mix_identity()["parser"], old.identity()["parser"])
        self.assertEqual(policy.mix_identity()["policy"], policy.sha(Path(policy.__file__)))
        self.assertNotEqual(policy.mix_identity(), old.identity())

    def test_no_old_alias_or_wrong_source(self):
        for run in (RUN.replace("mix42", "osr3_guard42"), RUN.replace("mix42", "dim42"),
                    RUN[:-1]+"2", "../"+RUN, RUN.upper(), RUN+"\n"):
            with self.assertRaises(ValueError):
                policy.host_proof(run, BRIDGE, replay=False)
            with self.assertRaises(ValueError):
                policy.parser_for(dict(self.binding, run=run))
        for bridge in (None, "../"+BRIDGE, BRIDGE.replace("_host_", "_bridge_")):
            with self.assertRaises(ValueError):
                policy.parser_for(dict(self.binding, host_bridge=bridge))
        self.inspect.assert_not_called()
        for key, bad in (("transport", "OSR2"), ("capture_class", 30), ("epoch", 98),
                         ("dim_camera", old.identity()), ("witness", "0"*64), ("witness", None)):
            with self.assertRaises(ValueError):
                policy.enabled(dict(self.binding, **{key: bad}))
        for key in policy.mix_identity():
            info = deepcopy(self.binding)
            info["dim_camera"][key] = None
            with self.assertRaises(ValueError):
                policy.parser_for(info)

    def test_every_ingress_gate_and_reader(self):
        for key in self.rtl:
            damaged = dict(self.rtl, **{key: None})
            self.inspect.return_value = (damaged, self.reader)
            with self.subTest(field=key), self.assertRaises(ValueError):
                policy.parser_for(self.binding)
        self.inspect.return_value = (dict(self.rtl, committed=True), self.reader)
        with self.assertRaises(ValueError):
            policy.enabled(self.binding)
        self.inspect.return_value = (self.rtl, dict(self.reader, worker="a"*64))
        with self.assertRaises(ValueError):
            policy.enabled(self.binding)
        for native in (dict(mode="direct", variant="ready3"), dict(mode="iocp", variant="legacy")):
            other = dict(self.reader, native=native)
            self.inspect.return_value = (self.rtl, other)
            self.versions.return_value = other
            with self.assertRaises(ValueError):
                policy.enabled(self.binding)
        self.inspect.return_value = (self.rtl, self.reader)
        self.versions.return_value = self.reader
        self.seal.side_effect = [HASH, "f"*64]
        with self.assertRaises(ValueError):
            policy.enabled(self.binding)

    def test_legacy_modes_untouched(self):
        previous = dict(run="dim42_"+STAMP+"_s1", epoch=99, capture_class=42,
                        transport="OSR2", dim_camera=old.identity())
        self.assertEqual(policy.identity(previous), old.identity())
        self.assertEqual(policy.parser_for(previous).push(c1())[0]["gain_code"], 372)
        with self.assertRaises(ValueError):
            policy.parser_for(dict(previous, host_bridge=BRIDGE, witness=HASH))
        for mode in ("osr3_guard42", "osr2_guard42", "guard42"):
            b = dict(run=mode+"_"+STAMP+"_s1")
            self.assertFalse(policy.enabled(b))
            self.assertIs(type(policy.parser_for(b)), old.regions.Parser)
            self.assertFalse(policy.parser_for(b).push(c1()))
            self.assertEqual(policy.parser_for(b).push(c1(248))[0]["gain_code"], 248)
            with self.assertRaises(ValueError):
                policy.enabled(dict(b, dim_camera=policy.mix_identity()))
            summary = dict(hardware_matches=False)
            self.assertIs(policy.audit(b, [], {}, summary), summary)
            self.assertEqual(summary, {"hardware_matches": False})
        self.inspect.assert_not_called()

    def test_only_locked_extra_step(self):
        parser = policy.parser_for(self.binding)
        self.assertIs(type(parser), old.Parser)
        self.assertIs(policy.decode, old.decode)
        self.assertIs(policy.permitted, old.permitted)
        stream = c1(248) + c1() + c1(flag=0xc0)
        rows = []
        for byte in stream:
            rows.extend(parser.push(bytes([byte])))
        self.assertEqual([(v["kind"], v["gain_code"]) for v in rows],
                         [("commit", 248), ("commit", 372), ("waiting", 372)])
        for bad in (c1(249), c1(371), c1(373), c1(372, 15679), c1(372, 15681),
                    c1(lock=1), c1(lock=2), c1()[:-2]+b"\0\0"):
            with self.assertRaises(ValueError):
                policy.decode(bad)

    def data(self):
        # A skipped exposure and independent u32/u64 rollover, not a reset.
        rows = [dict(frame_id=(i-45) % 2**32, cfg_epoch=99, certificate=dict(
            tick=((i-53)*642512) % 2**64, line_l=1305, line_r=1306))
            for i in range(128) if i != 50]
        timing = dict(counts={"complete": len(rows)}, spool=dict(
            readers=deepcopy(self.reader), format="OSR3", bytes_per_packet=1424))
        summary = dict(binding=deepcopy(self.binding), hardware_matches=True, hardware_errors={},
                       sensor={}, rate=dict(sensor_hz=27_000_000/642512))
        return rows, timing, summary

    def test_42hz_uses_exposures_and_rollover(self):
        rows, timing, summary = self.data()
        self.assertEqual(policy.osr3_issues(rows, timing, summary), {})
        self.assertIs(policy.audit(self.binding, rows, timing, summary), summary)
        self.assertTrue(summary["hardware_matches"])
        self.assertEqual(summary["sensor"]["capture_class"], 42)
        self.stats.assert_called_once_with([1306]*len(rows))
        for key, value, error in (("line_l", 1301, "swift_line_period"),
                                  ("line_r", 1311, "swift_line_period"),
                                  ("tick", 0, "swift_frame_period")):
            rows[6]["certificate"][key] = value
            self.assertIn(error, policy.osr3_issues(rows, timing, summary))
            rows = self.data()[0]
        rows[5]["cfg_epoch"] = 98
        rows[4]["frame_id"] = rows[3]["frame_id"]
        summary["rate"]["sensor_hz"] = float("nan")
        issues = policy.osr3_issues(rows, timing, summary)
        self.assertEqual(set(issues), {"osr3_epoch", "swift_frame_period", "swift_sensor_rate"})

    def test_rejected_packet_and_legacy_failure_never_pass(self):
        rows, timing, summary = self.data()
        summary.update(hardware_matches=False, hardware_errors={"crc": 2})
        policy.audit(self.binding, rows, timing, summary)
        self.assertFalse(summary["hardware_matches"])
        self.assertEqual(summary["hardware_errors"], {"crc": 2})
        for issue in ("tail_padding", "reserved_symbol", "invalid_clock", "size",
                      "stale_ccl", "no_metric_profile"):
            rows, timing, summary = self.data()
            timing["counts"][issue] = 2
            for repeat in range(2):
                policy.audit(self.binding, rows, timing, summary)
                self.assertFalse(summary["hardware_matches"])
                self.assertEqual(summary["hardware_errors"], {issue: 2})
        for field, value in (("readers", {}), ("format", "OSR2"), ("bytes_per_packet", 1440)):
            rows, timing, summary = self.data()
            timing["spool"][field] = value
            policy.audit(self.binding, rows, timing, summary)
            self.assertEqual(summary["hardware_errors"], {"osr3_reader": 1})
            self.assertFalse(summary["hardware_matches"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
