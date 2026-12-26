"""Synthetic station metadata only. No devices, captures, browsers or sockets."""
from contextlib import ExitStack, redirect_stdout
from copy import deepcopy
from io import StringIO
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import selection as station
import station_profile as policy


PROOF = "proof19_20260101_120005_000001"
WIRED = "trial19_20260101_120000_001"
FAMILIES = ("osr2_guard42", "dim42", "osr3_guard42")
MODES = dict(osr2_guard42="OSR2", dim42="OSR2", osr3_guard42="OSR3", osr1="OSR1", guard42="OSC9")


def write(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def evidence(enabled, view, n=400):
    rates = dict(average_hz=41, min_count=n)
    stages = dict.fromkeys(("rx", "analysis", "browser", "live_cuboid", "browser_cuboid",
                           "live_pose", "browser_pose"), rates)
    flow = dict(uart_all=True, uart_common=2520, span=2520, skipped_render=0,
                skipped_analysis=0, missing_before_accept=0)
    row = dict(view=view, pipeline=True, worker=False, lead=enabled, header_schedules=int(enabled),
               stages=stages, stream_floor_count_10s=n, min_300=n>=300, min_400=n>=400,
               nominal_10min=False, exposure_flow=flow, nic=dict(driver_discards=0),
               panel=dict(preview_hz=42, missing=0, issues={}, internal_ok=True, all_match=True),
               rx_to_animation_ms=[40, 80])
    if view == "depth-xyz":
        stages["browser_cloud"] = rates.copy()
        if enabled:
            row.update(entry="?pipeline=1&lead=1&view=depth-xyz",
                       spatial=dict(painted=0,withheld=0,candidates=0))
            for kind in ("xyz_facets","xyz_pose","xyz_cuboid"):
                stages[kind] = dict(average_hz=0, min_count=0)
        row["cloud"] = dict(empty=0, source="FPGA_XYZ_dual_axis", standalone=False)
    health = dict(recoveries=0, rebinds=0, omitted=0)
    if enabled:
        health["surface_lane"] = dict(adaptive=True)
    return dict(measured=[row], health=health)


class Profiles(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(TemporaryDirectory())).resolve(strict=True)
        self.active = self.root/"active_station.json"
        self.proof = self.root/PROOF
        self.proof.mkdir()
        (self.root/WIRED).mkdir()
        (self.root/WIRED/"result.txt").touch()
        stack.enter_context(patch.multiple(station, OUT=self.root, ACTIVE=self.active, RESULTS=self.root))
        stack.enter_context(patch.object(station.dim_receiver, "identity", return_value={"unit": "fixture"}))
        self.serve, self.run = Mock(), Mock(return_value="synthetic.json")
        stack.enter_context(patch.dict(sys.modules, {"contest_studio": SimpleNamespace(serve=self.serve),
                                                     "run_view": SimpleNamespace(run=self.run)}))
        self.read = stack.enter_context(patch.object(station, "read"))
        self.log = stack.enter_context(redirect_stdout(StringIO()))

    def select(self, family):
        mode = MODES[family]
        binding = dict(run=family+"_20260101_115900_000003_s1", wired=WIRED, transport=mode,
                       epoch=99, capture_class=42, accuracy_verified=False)
        native = dict(mode="iocp")
        if family == "dim42":
            binding.update(dim_camera=station.dim_receiver.identity())
        if mode == "OSR3":
            native.update(variant="ready3")
            bridge = self.root/"osr3_host_20260101_115800_000002.json"
            write(bridge, {"fixture": True})
            binding.update(host_bridge=bridge.name, witness=station.sha(bridge))
        start = dict(binding=binding, reader="iocp", receiver=dict(transport=mode, native=native))
        summary = dict(binding=binding, hardware_matches=True, hardware_errors={}, accuracy_verified=False,
                       matched=124, validated=124, rate=dict(delivered_hz=41.8))
        write(self.proof/"start.json", start)
        write(self.proof/"summary.json", summary)
        write(self.active, station.data(PROOF))
        return start

    def test_one_decision_for_live_and_bench(self):
        for family in FAMILIES:
            for default, request, enabled in [(False, None, False), (False, True, True), (True, None, True),
                                              (True, False, False), (True, True, True)]:
                with self.subTest(family=family, default=default, request=request), \
                        patch.object(policy, "ENHANCED_DEFAULT", default):
                    self.select(family)
                    before = self.active.read_bytes()
                    p = station.profile_for(station.selected(), request)
                    self.assertEqual(p.enhanced, enabled)
                    self.assertEqual(p.suffix, "?pipeline=1&lead=1&view=depth-xyz" if enabled else "?pipeline=1")
                    view = "depth-xyz" if enabled else "depth"
                    self.read.return_value = evidence(enabled, view)
                    station.launch(enhanced=request)
                    station.launch(60, enhanced=request)
                    self.serve.assert_called_with(trial19=PROOF, show=True, history=False, reader="iocp",
                        chart=True, registered=True, refinement="refine", lead=enabled, split_surface=enabled)
                    self.run.assert_called_with(PROOF, 60, [view], worker=False, reader="iocp", port=18719,
                        pipeline=True, lead=enabled, split_surface=enabled, nic=True, query_com9=True,
                        station_entry=enabled)
                    self.assertEqual(before, self.active.read_bytes())

    def test_default_uses_the_verified_direct_entry(self):
        for family in FAMILIES:
            self.select(family)
            entry = station.selected()
            self.assertTrue(station.profile_for(entry).enhanced)
            self.assertFalse(station.profile_for(entry, False).enhanced)
            self.assertEqual(station.profile_for(entry).view, "depth-xyz")
            self.assertEqual(station.profile_for(entry, False).view, "depth")

    def test_legacy_is_not_promoted(self):
        for family in ("guard42", "osr1"):
            self.select(family)
            with patch.object(policy, "ENHANCED_DEFAULT", True):
                self.assertFalse(station.profile_for(station.selected()).enhanced)
            with self.assertRaises(SystemExit):
                station.launch(enhanced=True)
        self.serve.assert_not_called()

    def test_missing_stale_or_unqualified(self):
        with self.assertRaisesRegex(SystemExit, "--select"):
            station.launch()
        self.select("osr2_guard42")
        summary = self.proof/"summary.json"
        write(summary, dict(station.get(summary), hardware_matches=False))
        with self.assertRaises(SystemExit):
            station.launch(60, enhanced=True)
        self.select("osr2_guard42")
        newer = self.root/"trial19_20260101_121000_002"/"load.tcl"
        newer.parent.mkdir()
        newer.touch()
        mtime = (self.root/WIRED/"result.txt").stat().st_mtime_ns + 2_000_000_000
        os.utime(newer, ns=(mtime, mtime))
        with self.assertRaisesRegex(SystemExit, "SRAM"):
            station.launch(enhanced=True)
        self.serve.assert_not_called()
        self.run.assert_not_called()

    def test_reader_binding_and_capability(self):
        for family in FAMILIES:
            start = self.select(family)
            for update in (dict(epoch=98), dict(capture_class=30), dict(transport="OSC9"),
                           dict(dim_camera={}) if family!="dim42" else dict(witness="unbound")):
                value = deepcopy(start)
                value["binding"].update(update)
                with self.subTest(family=family, update=update), self.assertRaises(ValueError):
                    policy.resolve(value["binding"], value, True)
            for field, update in [("reader", "wide"), ("receiver", dict(transport="OSC9", native={})),
                                  ("receiver", dict(transport=MODES[family], native=dict(mode="direct")))]:
                write(self.proof/"start.json", dict(start, **{field:update}))
                with self.assertRaises(SystemExit):
                    station.launch(enhanced=True)
        self.serve.assert_not_called()

    def test_osr3_requires_original_bridge_and_ready3(self):
        start = self.select("osr3_guard42")
        start["receiver"]["native"].pop("variant")
        write(self.proof/"start.json", start)
        with self.assertRaises(SystemExit):
            station.launch(enhanced=True)
        self.select("osr3_guard42")
        write(self.root/station.selected()["bridge"], {"fixture": False})
        with self.assertRaises(SystemExit):
            station.launch(600, enhanced=True)
        self.run.assert_not_called()
        self.serve.assert_not_called()

    def test_no_unobserved_promotion(self):
        self.select("osr2_guard42")
        for edit in (dict(view="depth"), dict(lead=False), dict(header_schedules=0),
                     dict(entry="?pipeline=1&lead=1"), dict(spatial=None),
                     dict(worker=True), dict(cloud=None), dict(cloud=dict(source="Q6_stride2", standalone=False))):
            trial = evidence(True, "depth-xyz")
            trial["measured"][0].update(edit)
            self.read.return_value = trial
            with self.subTest(edit=edit), self.assertRaises(SystemExit):
                station.launch(60, enhanced=True)
        trial = evidence(True, "depth-xyz")
        self.read.return_value = trial
        del trial["health"]["surface_lane"]
        with self.assertRaises(SystemExit):
            station.launch(60, enhanced=True)

    def test_challenge_and_empty_cloud_are_not_inferred_from_average(self):
        self.select("dim42")
        self.read.return_value = evidence(True, "depth-xyz", 399)
        station.launch(60, enhanced=True)
        self.assertIn("未达到 40 FPS", self.log.getvalue())
        self.read.return_value = evidence(True, "depth-xyz", 400)
        self.read.return_value["measured"][0]["stages"]["browser_cloud"]["min_count"] = 299
        with self.assertRaisesRegex(SystemExit, "点云"):
            station.launch(60, enhanced=True)
        self.read.return_value = evidence(True, "depth")
        station.launch(60, view="depth", enhanced=True)
        self.assertEqual(self.run.call_args.args[2], ["depth"])


if __name__ == "__main__":
    unittest.main()
