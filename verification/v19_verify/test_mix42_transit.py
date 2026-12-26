"""Offline fail-closed checks. --smoke RUN elaborates in a disposable directory.

Run under one CPU with -B. No test uses the project's stream evidence location.
"""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import mix42_transit as transit


# Deliberately independent from the parser's CASES and from its computed totals.
EXPECTED = dict(cases=4, packets=10, tails=4, commits=4, cancels=2, blocked=32,
                rises=1, falls=1, readback_faults=3, vts_preemptions=1, recovered=2)
EVENTS = (b"PASS TRANSIT 0 3 1 1 2 16 0 8\n"
          b"PASS TRANSIT 1 2 1 0 6 48 3 10\n"
          b"PASS TRANSIT 2 2 1 0 2 4 0 6\n"
          b"PASS TRANSIT 3 3 1 1 2 16 0 8\n"
          b"PASS MIX42 4 10 4 2\n"
          b"transit.sv:2: $finish called at 286378816 (1ps)\n")
BENCH = b"// Parser exercise\n$finish;\n"
DECL = (b"// header\nmodule stereo_vision_top #(parameter P=1)(\n"
        b"output wire [3:0] rj_err_flags, input wire clk\n);\n")


class TransitWitness(unittest.TestCase):
    def test_declaration_only(self):
        data = DECL + b"always @(posedge clk) $display(1);\nendmodule\n"
        self.assertEqual(transit._interface(data), DECL[:-1]+transit.PORT_END)
        for bad in (data+data, data.replace(b"[3:0]", b"[4:0]"), data.replace(b");", b")"),
                    data.replace(b"output", b"assign a=1; output")):
            with self.assertRaises(ValueError):
                transit._interface(bad)

    def test_force_inventory(self):
        bench = transit.raw(transit.BENCH)
        scope = transit._boundaries(bench)
        self.assertIn("u_init.rsp_rdata", scope["forced"])
        self.assertIn("engine.axis_send", scope["forced"])
        for line in (b"force dut.pause=0;", b"force dut.engine.outq.commit=1;",
                     b"force dut.stream_ok=1;", b"force dut.engine.meter.request=1;"):
            with self.assertRaises(ValueError):
                transit._boundaries(bench + b"\n" + line)
        with self.assertRaises(ValueError):
            transit._boundaries(bench.replace(b"force dut.link", b"force unknown"))

    def test_trace(self):
        for sample in (EVENTS, EVENTS.replace(b"\n", b"\r\n")):
            rows, summary = transit._events(sample, BENCH)
            self.assertEqual(summary, EXPECTED)
            self.assertEqual([r["blocked"] for r in rows], [8, 10, 6, 8])
            self.assertEqual([r["readbacks"] for r in rows], [16, 48, 4, 16])
            self.assertEqual([r["cancels"] for r in rows], [1, 0, 0, 1])

    def test_mutated_trace(self):
        lines = EVENTS.splitlines(keepends=True)
        for data in (EVENTS.replace(b"48 3 10", b"48 2 10"), EVENTS.replace(b"4 0 6", b"4 0 5"),
                     EVENTS.replace(b"16 0 8", b"16 0 7"), EVENTS.replace(b"2 1 0", b"2 1 1"),
                     b"".join(lines[1:]), lines[1]+lines[0]+b"".join(lines[2:]),
                     EVENTS+lines[0], b"warning\n"+EVENTS, EVENTS[:-1],
                     EVENTS.replace(b":2:", b":3:"), EVENTS.replace(b"816", b"817")):
            with self.subTest(data=data), self.assertRaises(ValueError):
                transit._events(data, BENCH)
        with self.assertRaises(ValueError):
            transit._events(EVENTS, BENCH+BENCH)

    def test_never_resume(self):
        # An existing directory must be rejected before even validating the source.
        with patch.object(transit.design, "folder", return_value=Path(__file__).resolve().parent), \
             patch.object(transit, "_inputs", side_effect=AssertionError("resumed")):
            with self.assertRaisesRegex(ValueError, "already exists"):
                transit.run(None)

    def test_collect_read_only(self):
        # No file creation. This parser unit test is not an evidence writer.
        root = Path(__file__).resolve().parent
        documents = {"scale.v": transit.SCALE, "transit.sv": BENCH, "vision_interface.v": DECL,
                     "compile.exit": b"0", "compile.log": b"", "exit.txt": b"0", "transit.log": EVENTS}
        meta = {"run": "synthetic parser fixture"}
        rows, _ = transit._events(EVENTS, BENCH)
        documents["transit.json"] = transit.design.dump(dict(meta, cases=rows, summary=EXPECTED,
                                                            log=transit.sha(EVENTS)))
        with patch.object(Path, "iterdir", side_effect=lambda: (root/n for n in documents)), \
             patch.object(transit, "raw", side_effect=lambda p: documents[p.name]), \
             patch.object(transit, "create", side_effect=AssertionError("unexpected writer")), \
             patch.object(transit, "_execute", side_effect=AssertionError("unexpected simulator")), \
             patch.object(transit, "_inputs", return_value=(meta, range(60), DECL, BENCH)), \
             patch.object(transit.design, "folder", return_value=root):
            report = transit.verify(None)
            self.assertEqual(report["receipt"], transit.sha(documents["transit.json"]))
            for name in list(documents):
                with self.subTest(file=name), patch.dict(documents, {name: documents[name]+b"!"}):
                    with self.assertRaises(ValueError):
                        transit.verify(None)
            with patch.dict(documents, {"extra": b""}), self.assertRaises(ValueError):
                transit.verify(None)


def smoke(name):
    """Exercise the real staged board, but only the temporary report collector."""
    project = transit.design.run_path(name)
    inputs = transit._inputs(project)
    with tempfile.TemporaryDirectory(dir=transit.design.OUT, prefix="mix42_smoke_") as tmp:
        root = Path(tmp)
        transit._simulate(project, root, *inputs[1:])
        sealed = transit._collect(root, *inputs, seal=True)
        restored = transit._collect(root, *inputs)
        transit.check(restored == sealed and sealed["summary"] == EXPECTED,
                      "MIX42 transient run did not round-trip")
    print("TEMP ONLY", sealed["summary"])


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--smoke":
        from track_limits import restrict
        restrict()
        smoke(sys.argv[2])
    else:
        unittest.main()
