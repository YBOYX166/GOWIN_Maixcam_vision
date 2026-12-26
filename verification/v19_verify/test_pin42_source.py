"""Small, synthetic Icarus A/B tests. No project or external device."""
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
from tempfile import mkdtemp
import unittest

import pin42_source as src

OSS = Path(os.environ.get("PG200_OSS", "D:/cerc01/oss-cad-suite")) / "bin"


def artifact(directory, name, data):
    with (directory / name).open("xb") as stream:
        stream.write(data)


def compile_and_run(tag, top, inputs, parameters=()):
    room = Path(mkdtemp(dir=src.OUT, prefix="pin42_study_" + tag + "_"))
    if room.resolve().parent != src.OUT.resolve():
        raise ValueError("unexpected study directory")
    print("digital only", room.name, flush=True)
    # One simulation unit is arbitrary. Only the 270:784 period ratio is physical.
    inputs = {"sim_units.sv": b"`timescale 1ps/1ps\n", **inputs}
    for name, data in inputs.items():
        artifact(room, name, data)
    env = dict(os.environ, PATH=os.pathsep.join([str(OSS), str(OSS.parent / "lib"), os.environ["PATH"]]),
               TEMP=str(room), TMP=str(room), TMPDIR=str(room))
    steps = [("iverilog", ["-g2012", "-DPIN42_DIGITAL_ONLY", "-s", top,
                            *parameters, "-o", "pin42.vvp", *inputs]),
             ("vvp", ["pin42.vvp"])]
    settings = dict(cwd=room, env=env, capture_output=True, timeout=120)
    if os.name == "nt":
        settings["creationflags"] = subprocess.CREATE_NO_WINDOW | subprocess.IDLE_PRIORITY_CLASS
    for tool, args in steps:
        suffix = ".exe" if os.name == "nt" else ""
        proc = subprocess.run([str(OSS / (tool + suffix)), *args], **settings)
        log = proc.stdout + proc.stderr
        artifact(room, tool + ".log", log)
        if proc.returncode or re.search(rb"warning:|error:|fatal:", log, re.I):
            raise AssertionError((tool, proc.returncode, log.decode("utf-8", "replace")[-1800:]))
    output = log.decode("utf-8", "strict")
    receipt = dict(simulation_only=True, external_timing_verified=False, build=False,
                   parent=src.PARENT, parent_sha256=src.EXPECTED,
                   input_sha256={k: sha256(v).hexdigest() for k, v in inputs.items()},
                   tools_sha256={p.name: sha256(p.read_bytes()).hexdigest() for p in
                                 (Path(__file__), Path(src.__file__), src.HERE / "pin42_link.svh")},
                   commands=steps, output_sha256=sha256(log).hexdigest(), result=output.splitlines())
    artifact(room, "run.json", (json.dumps(receipt, indent=2) + "\n").encode())
    print(output.strip(), flush=True)
    return output


class Pin42(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parent = src.load()
        cls.common = {name: cls.parent[name] for name in ("camera_lines_v9.v", "io_clocks_v8.v")}
        cls.common["pin42_front.v"] = (src.HERE / "pin42_front.v").read_bytes()

    def test_identity(self):
        orig = self.parent["contest_path_v9.v"]
        candidate = src.transform(orig)
        self.assertEqual(candidate.count(b"pin42_front #(.DATA_BITS(8))"), 2)
        for token in (b"    wire [7:0] raw_l=", b"    reset_v8 rc1("):
            before, after = orig.split(token)
            if b"raw_l" in token:
                self.assertTrue(candidate.endswith(token + after))
            else:
                self.assertTrue(candidate.startswith(before + token))
        for bad in (candidate, orig + b"\n", orig.replace(b"pc2,cr2", b"pc1,cr2"), bytearray(orig)):
            with self.assertRaises(ValueError):
                src.transform(bad)
        self.assertIn(b".href_left_async(cam1_href)", src.link(self.parent, True))
        self.assertIn(b".href_right_async(cam2_href)", src.link(self.parent, True))
        self.assertNotIn(b"pin42_front", src.link(self.parent, False))

    def pair_inputs(self):
        inputs = dict(self.common)
        for name in ("pair_timestamp_v6.v", "pair_boundary_v9.v", "line_pair_v9.v"):
            inputs[name] = self.parent[name]
        inputs["reference.sv"] = src.link(self.parent, False)
        inputs["candidate.sv"] = src.link(self.parent, True)
        return inputs

    def test_servo_edge(self):
        inputs = self.pair_inputs()
        inputs["vts_servo_fine_v9.v"] = self.parent["vts_servo_fine_v9.v"]
        inputs["pin42_gate.sv"] = (src.HERE / "pin42_gate.sv").read_bytes()
        output = compile_and_run("gate","tb_pin42_gate",inputs)
        self.assertIn("dt=-409/-408 dline=0/0 streak=0/1 request=1/0",output)
        self.assertIn("dt=-408/-409 dline=0/0 streak=1/0 request=0/1",output)

    def pair(self, width, row, phase):
        inputs = self.pair_inputs()
        inputs["pin42_pair.sv"] = (src.HERE / "pin42_pair.sv").read_bytes()
        args = [f"-Ptb_pin42.{key}={value}" for key, value in
                (("W",width), ("ROW",row), ("PHASE",phase))]
        output = compile_and_run(f"w{width}_p{phase}", "tb_pin42", inputs, args)
        self.assertEqual(output.count("PASS PAIR"), 1)
        self.assertIn(f"w={width} h=3 phase={phase} ", output)
        if width == 640:
            self.assertIn("commit=1 reject=0 pixel_fires=1920", output)
        else:
            self.assertIn("commit=8 reject=6", output)
        match = re.search(r"skew_minus_equal_plus=(\d+)/(\d+)/(\d+)", output)
        self.assertIsNotNone(match)
        return tuple(map(int, match.groups()))

    def test_phase_and_malformed(self):
        totals = [0,0,0]
        for phase in (36,204):
            totals = [a+b for a,b in zip(totals, self.pair(9,156,phase))]
        self.assertEqual(sum(totals), 30)
        self.assertTrue(all(totals))

    def test_full_width(self):
        self.pair(640,3792,84)

    def test_stopped_clock(self):
        inputs = dict(self.common)
        inputs["pin42_pause.sv"] = (src.HERE / "pin42_pause.sv").read_bytes()
        output = compile_and_run("pause", "tb_pin42_pause", inputs)
        self.assertIn("PASS PAUSE resume pending=1/0 after_edge=1/1", output)
        self.assertIn("PASS PAUSE reset pending=1/0 after_reset=0/0", output)

    def test_credit_boundary(self):
        inputs = dict(self.common)
        inputs["pin42_full.sv"] = (src.HERE / "pin42_full.sv").read_bytes()
        output = compile_and_run("credit", "tb_pin42_full", inputs)
        self.assertEqual(output.count("PASS FULL"), 4)
        self.assertEqual(output.count("next_good=1/1"), 4)
        self.assertIn("mode=1 first_byte_full=1/0 overflow=1/0 rows=16/17 bad=1/0 good=0/1", output)
        self.assertIn("mode=3 first_byte_full=0/0 overflow=1/1 rows=17/17 bad=0/0 good=0/0", output)


if __name__ == "__main__":
    unittest.main()
