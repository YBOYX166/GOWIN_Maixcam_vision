"""Single-process arithmetic and small pin-level tests. No device, PDS or image input."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import speed48_source as s

HERE = Path(__file__).resolve().parent
OSS = Path(os.getenv("PG200_OSS", "D:/cerc01/oss-cad-suite"))
V10 = HERE.parent / "v10_verify" / "tb_camera_sccb_v10.sv"
EDIT = s._one


def _run(dut, sources, args=(), defines=()):
    """Only ephemeral experiments, child-local environment, short hard timeout."""
    env = dict(os.environ, PATH=os.pathsep.join([str(OSS / "bin"), str(OSS / "lib"), os.environ["PATH"]]))
    with tempfile.TemporaryDirectory(prefix="speed48_") as work:
        root = Path(work)
        for name, data in sources.items():
            (root / name).write_bytes(data)
        units = [n for n in sources if n.endswith((".sv", ".v"))]
        log = ""
        for tool, switches in (("iverilog", ("-g2012", "-s", dut, *defines, "-o", "speed48.vvp", *units)),
                               ("vvp", ("speed48.vvp", *args))):
            proc = subprocess.run([str(OSS / "bin" / (tool+".exe")), *switches], cwd=root, env=env,
                                  capture_output=True, timeout=30)
            log += (proc.stdout + proc.stderr).decode("utf8", "replace")
            if proc.returncode or any(w in log for w in ("FATAL", "ERROR", "warning:")):
                raise AssertionError(log[-1800:])
        return log


def camera(files):
    """Reuse only the frozen pin driver and its VSYNC-shadow sensor peer."""
    fixture = V10.read_bytes()
    if s.sha(fixture) != "f6e18bcfb8af3ad14724abbce228ac7a30f17d1c18e4908e42abeee61f5a55d0":
        raise ValueError("changed pin fixture")
    tb = fixture.split(b"    task issue(", 1)[0]
    tb = EDIT(tb, b"    ov5640_dual_init_sync #", b"    wire boot_fault;\n    ov5640_dual_init_sync #")
    tb = EDIT(tb, b".clk(clk),.rst(rst),", b".clk(clk),.rst(rst),.startup_fault(boot_fault),")
    tb = EDIT(tb, b"            k=slot(sub);\n            if(sub==",
              b"            watch_write(bus,sub,value);\n            k=slot(sub);\n            if(sub==")
    tb = EDIT(tb, b"else if(sub==16'h300b)tx=8'h40;",
              b"else if(sub==16'h300b)tx=8'h40;\n"
              b"                            else if(boot_reads[bus]<45)watch_read(bus,sub,tx);")
    tb = EDIT(tb, b"tx=live[bus][k];", b"tx=live[bus][k];\n"
              b"                                if(k==9 && bus==2 && wrong_runtime_vts)tx=tx^1;")
    tb = EDIT(tb, b"            rst=0;wait(done);@(negedge clk);",
              b"            init_peer();rst=0;wait(done);@(negedge clk);\n"
              b"            if(test_case!=0)check_fault();else")
    peer, rest = (HERE / "speed48_sccb.svh").read_bytes().split(b"    task automatic change_vts", 1)
    anchor = b"    function integer slot("
    tb = EDIT(tb, anchor, peer + anchor) + b"    task automatic change_vts" + rest
    write = s.words(files[s.ROM])
    # Independent of the mask in the RTL. PAD and bypass checks follow standby.
    reads = [0x3008, 0x3103, 0x3039, 0x3037, 0x3036, 0x3037, 0x3034, 0x3035, 0x3108,
             0x4300, 0x3008, 0x3035, 0x3036, 0x3814, 0x3815, *range(0x3800, 0x3810),
             0x3A02, 0x3A03, 0x3A08, 0x3A09, 0x3A0A, 0x3A0B, 0x3A0E, 0x3A0D,
             0x3A14, 0x3A15, 0x460C, 0x3824, 0x3103, 0x3008]
    fixture_files = {name: files[name] for name in ("i2c_master.v", s.INIT, s.ROM)}
    fixture_files["speed48_tb.sv"] = tb
    fixture_files["speed48_write.hex"] = "".join(f"{i:06x}\n" for i in write).encode()
    fixture_files["speed48_read.hex"] = "".join(f"{i:04x}\n" for i in reads).encode()
    return _run("tb_camera_sccb_v10", fixture_files)


class CandidateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (HERE.parents[1] / ".sim_out" / "v19" / s.PARENT).is_dir():
            raise unittest.SkipTest("sealed Guard42 source not installed, cannot claim simulation pass")
        cls.base, cls.panel = s.load_verified()
        cls.trial = s.transform(cls.base)

    def test_delta(self):
        self.assertEqual(s.digest(self.base), s.SOURCE_MAP)
        self.assertEqual(s.transform(self.base), self.trial)
        self.assertEqual(set(self.trial), set(self.base))
        self.assertEqual({k for k, v in self.trial.items() if self.base[k] != v}, set(s.CHANGED))
        parent, trial = map(s.words, [self.base[s.ROM], self.trial[s.ROM]])
        self.assertEqual([(k, a, b) for k, (a, b) in enumerate(zip(parent, trial)) if a != b],
                         [(4, 0x303662, 0x303638), (5, 0x303713, 0x303703), (211, 0x303662, 0x303638),
                          (241, 0x3A099E, 0x3A09D8), (243, 0x3A0B59, 0x3A0B89)])
        for file in ("depth_profile.vh", "osr3_queue_v19.v", "osr3_xyz12_v19.v",
                     "osr3_pack_v19.v", "osr3_mac_v19.v", "vts_servo_fine_v9.v"):
            self.assertEqual(self.trial[file], self.base[file])
        for token in (b"V9_CFG_EPOCH=16'd99", b"V9_FRAC=6", b"V9_DMAX=96", b"V9_IMG_W=640", b"V9_IMG_H=480"):
            self.assertIn(token, self.trial["depth_profile.vh"])
        for token in (b".PERIOD(2304),.HIGH(26)", b".LIMIT(14000)", b".USE_ZNCC(1)",
                      b".FB_MODE_II2(0)", b".STRICT_C63(1)", b".GRID_VERIFY_V9(1)"):
            self.assertIn(token, self.trial[s.PATH])
        for token in (b".LINE_CYCLES(1143)", b".MAX_SKEW_CYC(280257)",
                      b".rst(rst || !speed48_model || !cam_por[19])",
                      b"wire stream_ok=speed48_rate && exact_sync", b"stream_ok && !pause,pair_ready"):
            self.assertIn(token, self.trial[s.BOARD])
        self.assertEqual(self.trial[s.BOARD].count(b"speed48_model && cam_por[19] && !camera_startup_fault"), 2)
        for old, new in ((self.panel, s.constraints(self.panel)), (self.base[s.IO], self.trial[s.IO])):
            self.assertEqual(new.count(b"-period {11.120}"), 2)
            self.assertEqual(new.replace(b"-period {11.120}", b"-period {12.755}"), old)

    def test_reject(self):
        for bad in (self.trial, {**self.base, "xxx": b""}, {**self.base, s.ROM: b"bad"},
                    {n: v for n, v in self.base.items() if n != s.IO},
                    {**self.base, s.BOARD: bytearray(self.base[s.BOARD])}):
            with self.assertRaises(ValueError):
                s.transform(bad)
        with self.assertRaises(ValueError):
            s.constraints(s.constraints(self.panel))

    def test_sensor_pins(self):
        log = camera(self.trial)
        self.assertIn("REJECT startup eye=1 sub=3037", log)
        self.assertIn("REJECT startup eye=2 sub=380f", log)
        self.assertIn("PASS speed48 SCCB boot=45/45 VTS=985,984,992,984 fault=1", log)

    def test_guard_default_off_and_synthesis_inhibited(self):
        self.assertIn(s.INHIBIT, self.trial[s.BOARD])
        self.assertTrue(self.trial[s.BOARD].endswith(s.MONITOR))
        bench = EDIT((HERE / "speed48_rate.sv").read_bytes(), b"/*speed48_inhibit*/", s.INHIBIT)
        parts = {"speed48_rate.sv": bench, "speed48_monitor.v": s.MONITOR,
                 "pair_boundary_v9.v": self.trial["pair_boundary_v9.v"]}
        for switches in ((), ("-DSPEED48_DIGITAL_ONLY", "-DSYNTHESIS"),
                         ("-DSPEED48_DIGITAL_ONLY", "-DEXPECT_ENABLED")):
            with self.subTest(branch=switches):
                log = _run("speed48_rate", parts, defines=switches)
                self.assertIn("PASS speed48 rate, skew window, u64 wrap, ticket, timeout", log)

    def test_servo(self):
        bench = (HERE / "tb_osr2_boot_servo.sv").read_bytes()
        self.assertEqual(s.sha(bench), "9a5bf8e78e9fb6411dea6ffb6d637cb5e08ad6eb5e9203883b8efc1ea6103222")
        # Variable HREF ticks at 27 MHz. Synthetic wake offset, no measured input.
        for old, new in ((1305, 1142), (1306, 1143), (321256, s.HALF), (326, 286),
                         (407, 356), (408, 357), (409, 358), (570, 499), (571, 500), (572, 501)):
            self.assertIn(str(old).encode(), bench)
            bench = bench.replace(str(old).encode(), str(new).encode())
        name = "vts_servo_fine_v9.v"
        log = _run("tb_osr2_boot_servo", {name: self.trial[name], "speed48_servo.sv": bench},
                   args=("+WAKE=6800",))
        self.assertIn("PASS SETS 92 MAX_CORR ", log)
        self.assertEqual(log.count("WAKE "), 8)

    def test_ordinary_packets(self):
        parts = {name: self.trial[name] for name in ("osr3_queue_v19.v", "osr3_mac_v19.v",
                 "osr3_pack_v19.v", "osr3_xyz12_v19.v", "contest_crc_v9.v", "xyz8_v12.v")}
        parts["speed48_tx.sv"] = (HERE / "speed48_tx.sv").read_bytes()
        log = _run("speed48_tx", parts)
        self.assertIn("PASS speed48 tx packets=4 ticks=2304 bytes=1478 E99 abort=1 commits=0", log)


class BudgetTests(unittest.TestCase):
    def test_nominal_only(self):
        b = s.budget()
        self.assertEqual((s.HMIN, s.HMAX, s.FMIN, s.FMAX, s.HALF), (1139, 1147, 560516, 563890, 280257))
        self.assertLess(2 * s.HALF, s.FMIN)
        self.assertEqual(b["shutter_us"], 20737.5)
        self.assertAlmostEqual(b["nominal_fps"], 48.025796714)
        self.assertAlmostEqual(b["wire_mbps"], 610.822819114)
        self.assertAlmostEqual(b["nominal_tx_limit_fps"], 50.846740602)
        self.assertLess(s.WAIT, 13 * s.HMIN)
        self.assertGreater(18500, 16 * s.HMAX)
        self.assertFalse(b["hardware_enabled"])
        self.assertIsNone(b["physical_pass"])
        self.assertIsNone(b["sta_pass"])
        self.assertTrue(b["blocked_by"])


if __name__ == "__main__":
    unittest.main()
