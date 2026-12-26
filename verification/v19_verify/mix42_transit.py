"""MIX42 closed-loop transport/optics boundary experiment.

run() creates a single-use stream witness. verify() only reads and hashes.
The vision kernel is an explicit port-only boundary. No missing-module
option, transport replacement, serialized hardware addresses or device IO.
Successful traces describe accelerated RTL transactions, never camera FPS.
"""
import argparse
from pathlib import Path
import re
import subprocess
import tempfile

import board19_mix42_stage as design
import board19_gate as base
from board19_pins import check, create, raw, sha


SCRIPT = Path(__file__).resolve()
BENCH = SCRIPT.with_name("mix42_transit_tb.v")
VISION = "stereo_vision_top.v"
TOP = "mix42_transit"
SCALE = b"`timescale 1ns/1ps\n"
PORT_END = b"\nassign rj_err_flags = 4'b0000;\nendmodule\n"
FILES = {"scale.v", "vision_interface.v", "transit.sv", "compile.exit", "compile.log",
         "exit.txt", "transit.log"}
FIELDS = ("packets", "commits", "cancels", "launches", "readbacks", "faults", "blocked")
CASES = (
    ("rise", (3, 1, 1, 2, 16, 0, 8)),
    ("bad_low_gain_right", (2, 1, 0, 6, 48, 3, 10)),
    ("vts_preempts", (2, 1, 0, 2, 4, 0, 6)),
    ("fall", (3, 1, 1, 2, 16, 0, 8)),
)
FINISH_PS = 286378816


def _interface(data):
    """Keep the exact declaration from the locked file and no implementation."""
    start = b"module stereo_vision_top #("
    cut = re.search(rb"^\);\r?$", data, flags=re.M)
    check(data.count(start) == 1 and cut and data.index(start) < cut.start(),
          "unrecognised vision port list")
    header = data[:cut.start()+2]
    clean = re.sub(rb"//[^\r\n]*", b"", header)
    check(clean.lstrip().startswith(start) and clean.count(b";") == 1 and
          re.search(rb"output\s+wire\s+\[3:0\]\s+rj_err_flags\s*,", clean) and
          not re.search(rb"\b(assign|initial|always|endmodule)\b|`", clean),
          "unexpected code or changed join status in vision declaration")
    return header + PORT_END


def _boundaries(bench):
    # A readable inventory, also reject accidentally overriding the condition
    # under test. The independent final gate pins the complete Python and HDL.
    forced = re.findall(rb"\bforce\s+dut\.([.\w]+)\s*=", bench)
    actual = sorted(name.decode("ascii") for name in forced)
    board = ("locked pix tx link line_valid line_left line_right pair_valid pair_dt_cyc "
             "pair_dline pair_id c1_fcnt c2_fcnt u_init.rsp_rdata").split()
    engine = ("booted boot_failure frame_ready rv lv rf lf ry ly re le rb lb v axis_fault "
              "raw_closed raw_failed stats_ready certificate drops done ofid ocal epoch "
              "axis_send axis_data axis_first axis_last").split()
    check(actual == sorted(board + ["engine."+key for key in engine]),
          "unexpected forced boundary in MIX42 transit")
    return dict(forced=actual, vision="port list only, rj_err_flags=0", pll_and_link="forced",
                start="after POR, both cameras locked, fourth pair required",
                meter="synthetic ROI sums and five-event streak before commit",
                row="only terminal row markers, sent state seeded",
                raster="last 480 tuples, prior sequence and TX ownership seeded at 1065",
                crc="all seven bytes of each suffix tuple, initial state ffffffff",
                certificate="synthetic owner repeated, not metrology",
                sccb="transaction peer after bus wrapper, grouped writes take effect on VS",
                clock="accelerated VS, independent 27 MHz and 125 MHz domains",
                output="internal GMII before PHY and quiet mask",
                not_covered=["sensor pins", "full-frame acceptance", "vision arithmetic",
                             "XYZ accuracy", "receiver software", "physical link", "timing"])


def _inputs(project):
    manifest = design.verify(project)
    tools = design.tool_check(project)
    check(manifest["run"] == project.name and manifest["firmware"] == "OSR3_DIM42" and
          manifest["guard42"] is True and manifest["dim42"] is True and manifest["bank42"] is True and
          manifest["gain_q4"] == [248, 372] and manifest["max_exposure_q4"] == 15680 and
          manifest["toolchain"] == tools and all(manifest[k] == v for k, v in design.WIRE.items()),
          "wrong transit input project")
    files = manifest["hdl"]
    units = sorted(k for k in files if k.endswith(".v") and k != VISION)
    required = set(design.ADDED) | {design.ENGINE, design.INIT, "contest_board_v9.v",
                                    "pair_boundary_v9.v", "line_pair_v9.v", "vts_servo_fine_v9.v"}
    check(len(units) == 60 and required <= set(units) and VISION in files and
          set(units).isdisjoint(design.mix.REMOVED), "incomplete transit hierarchy")
    header = _interface(design.pinned(project/"src"/VISION, files[VISION]))
    design.pinned(base.PARENT/"stubs.v", base.STUBS)
    bench = raw(BENCH)
    meta = dict(run=project.name, source=sha(raw(project/"assembly.json")), tools=tools,
                firmware=manifest["firmware"], protocol=manifest["receiver_mode"],
                version=manifest["version"], program=sha(raw(SCRIPT)), harness=sha(bench),
                stubs=base.STUBS, synthetic=True, physical=False, hardware=False, accelerated=True,
                external_pass=None, new_full_exposures=0, low_light_measured=False,
                elaboration=dict(rtl=len(units), staged=len(units)+1, interface=VISION,
                                 header=sha(header), scale=sha(SCALE), top=TOP, diagnostics=sha(b"")),
                scope=_boundaries(bench))
    return meta, units, header, bench


def _events(data, bench):
    """One exact trace, in order, with no extra accepts, X diagnostics or restarts."""
    check(bench.count(b"$finish;") == 1, "ambiguous transit completion")
    line = bench[:bench.index(b"$finish;")].count(b"\n")+1
    expected = []
    rows = []
    for index, (name, values) in enumerate(CASES):
        expected.append("PASS TRANSIT " + " ".join(map(str, (index, *values))))
        rows.append(dict(name=name, **dict(zip(FIELDS, values, strict=True))))

    def total(key):
        return sum(case[key] for case in rows)

    expected.append(f"PASS MIX42 {len(rows)} {total('packets')} {total('commits')} {total('cancels')}")
    expected.append(f"transit.sv:{line}: $finish called at {FINISH_PS} (1ps)")
    check(data.replace(b"\r\n", b"\n") == ("\n".join(expected)+"\n").encode("ascii"),
          "unexpected MIX42 control or transport trace")
    summary = dict(cases=len(rows), packets=total("packets"), tails=total("commits"),
                   commits=total("commits"), cancels=total("cancels"), blocked=total("blocked"),
                   rises=int(rows[0]["packets"] == 3), falls=int(rows[3]["packets"] == 3),
                   readback_faults=total("faults"), vts_preemptions=int(rows[2]["readbacks"] == 4),
                   recovered=sum(int(case["packets"] == 3) for case in rows))
    return rows, summary


def _execute(args, workspace):
    result = subprocess.run(args, cwd=workspace, env=design.dim.environment(workspace),
                            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, timeout=60,
                            creationflags=subprocess.CREATE_NO_WINDOW | subprocess.IDLE_PRIORITY_CLASS)
    check(result.returncode == 0, "transit subprocess failed with exit " + str(result.returncode))
    return result.stdout


def _simulate(project, root, units, header, bench):
    src = project/"src"
    create(root/"scale.v", SCALE)
    create(root/"vision_interface.v", header)
    create(root/"transit.sv", bench)
    # Never retain machine-generated VVP containing project endpoint constants.
    with tempfile.TemporaryDirectory(dir=design.OUT, prefix="mix42_transient_") as directory:
        workspace = Path(directory)
        check(workspace.resolve(strict=True) == workspace, "indirect transit workspace")
        for name in ("scale.v", "vision_interface.v", "transit.sv"):
            create(workspace/name, raw(root/name))
        compile_cmd = [design.OSS/"bin/iverilog.exe", "-g2012", "-I", src, "-s", TOP,
                       "-o", "transit.vvp", "scale.v", base.PARENT/"stubs.v", "vision_interface.v",
                       *(src/k for k in units), "transit.sv"]
        diagnostics = _execute(compile_cmd, workspace)
        check(diagnostics == b"", "diagnostic during transit elaboration")
        create(root/"compile.exit", b"0")
        create(root/"compile.log", diagnostics)
        events = _execute([design.OSS/"bin/vvp.exe", "transit.vvp"], workspace)
        _events(events, bench)
        create(root/"exit.txt", b"0")
        create(root/"transit.log", events)


def _collect(root, meta, units, header, bench, *, seal=False):
    expected = FILES if seal else FILES | {"transit.json"}
    check(root.resolve(strict=True) == root and root.is_dir() and
          {p.name for p in root.iterdir()} == expected, "wrong transit evidence file set")
    check(len(units) == 60 and raw(root/"scale.v") == SCALE and raw(root/"transit.sv") == bench and
          raw(root/"vision_interface.v") == header and raw(root/"compile.log") == b"" and
          raw(root/"compile.exit") == raw(root/"exit.txt") == b"0",
          "transit inputs or exit status changed")
    events = raw(root/"transit.log")
    rows, summary = _events(events, bench)
    result = dict(meta, cases=rows, summary=summary, log=sha(events))
    content = design.dump(result)
    if seal:
        create(root/"transit.json", content)
    check(raw(root/"transit.json") == content, "changed MIX42 transit witness")
    return dict(result, receipt=sha(content))


def verify(project):
    """Strictly read-only. Does not elaborate RTL, run an executable or create files."""
    return _collect(design.folder(project, "stream"), *_inputs(project))


def run(project):
    """No overwrite or resumption, including any interrupted evidence directory."""
    root = design.folder(project, "stream")
    check(not root.exists(), "MIX42 transit evidence already exists")
    inputs = _inputs(project)
    root.mkdir()
    _simulate(project, root, *inputs[1:])
    check(inputs == _inputs(project), "MIX42 input changed during transit simulation")
    return _collect(root, *inputs, seal=True)


if __name__ == "__main__":
    from track_limits import restrict
    restrict()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project")
    parser.add_argument("--simulate", action="store_true")
    args = parser.parse_args()
    project = design.run_path(args.project)
    print((run if args.simulate else verify)(project))
