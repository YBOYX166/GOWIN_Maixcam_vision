"""Synthetic envelope tests. Never read deployed projects or launch RTL tools."""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import mix42_logic as logic


stage, meter = logic.design, logic.meter
PASS = (b"Of those cells 558 are proven and 0 are unproven\n"
        b"SAT proof finished - no model found: SUCCESS!\n"
        b"Proof for induction step holds.\nEquivalence successfully proven!\n")
COUNTER = (b"Of those cells 557 are proven and 1 are unproven\n"
           b"SAT proof finished - model found: FAIL!\n"
           b"ERROR: Found 1 unproven $equiv cells\n\\m.grow_gold \\m.grow_gate\n")
EVENTS = (b"PASS METER 9 54 5\nPASS PRIORITY PARTIAL CANCEL VTS FAULT RESET\n"
          b"PASS HANDOFF 84 196\nboard.sv:%d: $finish called at 1961000 (1ps)\n"
          % (logic.BOARD.split(b"$finish;")[0].count(b"\n")+1))


class Mix42Logic(unittest.TestCase):
    def setUp(self):
        scope = ExitStack()
        self.addCleanup(scope.close)
        enter = scope.enter_context
        path = Path(enter(TemporaryDirectory(prefix="fake_mix42_"))).resolve(strict=True)
        self.temp = path
        enter(patch("subprocess.run", side_effect=AssertionError("no external process")))
        enter(patch.multiple(stage, OUT=path, PARENT=path/"guard", OSR3=path/"bank", DIM42=path/"dim"))
        enter(patch.multiple(meter.design, PARENT=stage.PARENT, PINS=path/"pins"))
        enter(patch.multiple(meter.base, PARENT=path/"stub", STUBS=logic.sha(b"mock")))
        self.project = stage.run_path("mix42_20990101_010203_000004_s1")
        self.root = stage.folder(self.project, "logic")

        old = stage.METER+b")(); wire grow=1; endmodule\n"
        new = stage.METER+b")(); wire grow=0; endmodule\n"
        base = b"module base; endmodule\n"
        bank = b"module bank; endmodule\n"
        shell = (b"wire [19:0] exp_q4=4096;\nwire [9:0] gain_q4=32;\n"
                 b"contest_path_v9 engine(exp_q4,gain_q4,stream_ok && vts_ready && !vts_req,")
        for root, body in ((stage.PARENT, base+old), (stage.OSR3, bank+old), (stage.DIM42, base+new)):
            (root/"src").mkdir(parents=True)
            logic.create(root/"src"/stage.ENGINE, body)
        logic.create(stage.DIM42/"src"/stage.INIT, b"new camera")
        meter.base.PARENT.mkdir()
        logic.create(meter.base.PARENT/"stubs.v", b"mock")
        (meter.design.PINS/"src").mkdir(parents=True)
        logic.create(meter.design.PINS/"src"/meter.pins.HARN, shell)
        trial = {"inputs": {meter.pins.HARN: logic.sha(shell)}}
        enter(patch.object(meter.digital, "prior", return_value=({}, trial, {}, {})))

        files = dict.fromkeys(stage.ADDED, b"bank")
        files.update({stage.ENGINE: bank+new, stage.INIT: b"new camera",
                      "highlight_v11.v": b"highlight", "contest_board_v9.v": b"board"})
        files.update({f"u{i}.v": b"unit" for i in range(61-len(files))})
        files[stage.PROFILE] = b"header"
        self.src = self.project/"src"
        self.src.mkdir(parents=True)
        for name, data in files.items():
            logic.create(self.src/name, data)
        self.manifest = dict(run=self.project.name, firmware="OSR3_DIM42", guard42=True,
                             bank42=True, dim42=True, gain_q4=[248, 372], max_exposure_q4=15680,
                             hdl=stage.mix.hashes(files), toolchain=logic.sha(b"tools"), **stage.WIRE)
        logic.create(self.project/"assembly.json", stage.dump(self.manifest))
        enter(patch.object(stage, "verify", return_value=self.manifest))
        enter(patch.object(stage, "tool_check", return_value=self.manifest["toolchain"]))
        self.seen = []
        self.answers = {"fixed": (0, PASS), "old_ceiling": (1, COUNTER),
                        "elaboration": (0, b""), "compile": (0, b""), "board": (0, EVENTS)}
        enter(patch.object(meter, "execute", self.fake))

    def fake(self, args, cwd):
        program = args[0].name
        if program == "yosys.exe":
            self.assertEqual(cwd.parent, self.root)
            name = cwd.name
        else:
            self.assertEqual(cwd, self.root)
            if program == "iverilog.exe":
                name = "elaboration" if "-tnull" in args else "compile"
                top = meter.base.TOP if name == "elaboration" else "dim42_board_test"
                self.assertEqual(args[args.index("-s")+1], top)
                self.assertEqual(args[args.index("scale.v")+1], meter.base.PARENT/"stubs.v")
                self.assertEqual([p for p in args if isinstance(p, Path) and p.parent == self.src],
                                 sorted(self.src.glob("*.v"), key=lambda p: p.name))
                if name == "compile":
                    self.assertEqual(args[-1], "board.sv")
                    logic.create(cwd/"board.vvp", b"mocked vvp output")
            else:
                self.assertEqual((program, args[1:]), ("vvp.exe", ["board.vvp"]))
                name = "board"
        self.seen.append(name)
        return self.answers[name]

    def snapshot(self):
        return {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in self.temp.rglob("*") if p.is_file()}

    def test_single_run_and_no_recompile(self):
        before = self.snapshot()
        receipt = logic.run(self.project)
        after = self.snapshot()
        self.assertEqual(before, {p: v for p, v in after.items() if self.root not in p.parents})
        self.assertEqual(receipt["formal"]["fixed"]["proven"], 558)
        self.assertEqual(receipt["formal"]["old_ceiling"]["unproven"], 1)
        self.assertEqual(receipt["elaboration"]["rtl"], 61)
        self.assertEqual(receipt["top"]["states"], 84)
        self.assertEqual(receipt["top"]["clock_edges"], 196)
        self.assertFalse(receipt["physical"] or receipt["hardware"] or receipt["low_light_measured"])
        self.assertEqual(receipt["new_full_exposures"], 0)
        self.assertEqual(receipt["receipt"], logic.sha(logic.raw(self.root/"logic.json")))
        self.assertEqual(receipt, logic.verify(self.project))
        with self.assertRaises(ValueError):
            logic.run(self.project)
        self.assertEqual(after, self.snapshot())
        self.assertEqual(self.seen, ["fixed", "old_ceiling", "elaboration", "compile", "board"])

    def test_modified_or_extra_evidence_fails_without_tools(self):
        logic.run(self.project)
        self.seen.clear()
        for path in self.root.rglob("*"):
            if path.is_file():
                with self.subTest(artifact=path.relative_to(self.root)):
                    saved = path.read_bytes()
                    path.write_bytes(saved+b"!")
                    with self.assertRaises(ValueError):
                        logic.verify(self.project)
                    path.write_bytes(saved)
        logic.verify(self.project)
        logic.create(self.root/"unexpected", b"x")
        with self.assertRaises(ValueError):
            logic.verify(self.project)
        self.assertFalse(self.seen)

    def test_unrelated_failure_is_not_a_counterexample(self):
        self.answers["old_ceiling"] = (1, COUNTER.replace(b"grow_gold", b"other"))
        with self.assertRaises(ValueError):
            logic.run(self.project)
        self.assertEqual(self.seen, ["fixed", "old_ceiling"])
        self.assertFalse((self.root/"logic.json").exists())

    def test_warning_leaves_unsealed_nonresumable_evidence(self):
        self.answers["elaboration"] = (0, b"warning\n")
        for fn in (logic.run, logic.run, logic.verify):
            with self.assertRaises(ValueError):
                fn(self.project)
        self.assertEqual(self.seen, ["fixed", "old_ceiling", "elaboration"])
        self.assertFalse((self.root/"logic.json").exists())

    def test_reject_wrong_duration_source_or_state_trace(self):
        logic._events(EVENTS.replace(b"\n", b"\r\n"))
        for data in (EVENTS.replace(b"1961000", b"1961"), EVENTS.replace(b"ps", b"ns"),
                     EVENTS.replace(b"84 196", b"84 195"), EVENTS.replace(b"9 54", b"9 53"),
                     EVENTS.replace(b"board.sv:", b"board.sv:9"), EVENTS+b"warning\n"):
            with self.assertRaises(ValueError):
                logic._events(data)

    def test_wrong_ownership_and_wrong_count_fail_before_tools(self):
        bank = stage.OSR3/"src"/stage.ENGINE
        saved = bank.read_bytes()
        for data in (saved.replace(b"grow=1", b"grow=0"), saved.replace(b"bank", b"wrong")):
            bank.write_bytes(data)
            with self.assertRaises(ValueError):
                logic.run(self.project)
        bank.write_bytes(saved)
        del self.manifest["hdl"][stage.ADDED[0]]
        with self.assertRaises(ValueError):
            logic.run(self.project)
        self.assertFalse(self.seen or self.root.exists())


if __name__ == "__main__":
    unittest.main()
