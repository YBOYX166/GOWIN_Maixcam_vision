"""MIX42 logic witnesses. Only run() may start tools or create new evidence.

The fixed DVP aperture is the equivalence domain. The old dark ceiling must
produce a counterexample. The separate 61-file bench shortens POR and pixel
accumulation and does not claim real exposures, SCCB pin coverage or timing.
"""
import argparse
from hashlib import sha256
from pathlib import Path
import re

import board19_mix42_stage as design
import board19_dim42_logic as meter
from board19_pins import check, create, raw, sha


CASES = (("fixed", False), ("old_ceiling", True))
# OSR3 packer declares 1ns/1ps. Give the same units to modules with no
# directive, without changing the stored RTL or suppressing any warnings.
SCALE = b"`timescale 1ns/1ps\n"
BOARD = SCALE + meter.BOARD
_ROOT = {"fixed", "old_ceiling", "scale.v", "board.sv", "elaboration.log",
         "elaboration.exit", "compile.log", "compile.exit", "board.vvp", "board.log", "exit.txt"}
_FORMAL = {"miter.v", "prove.ys", "proof.log", "exit.txt"}


def _inputs(project):
    manifest = design.verify(project)
    tools = design.tool_check(project)
    check(manifest["run"] == project.name and manifest["firmware"] == "OSR3_DIM42"
          and manifest["guard42"] is True and manifest["bank42"] is True and manifest["dim42"] is True
          and manifest["gain_q4"] == [248, 372] and manifest["max_exposure_q4"] == 15680
          and all(manifest[k] == v for k, v in design.WIRE.items())
          and manifest["toolchain"] == tools and design.OSS == meter.design.OSS
          and design.PARENT == meter.design.PARENT, "wrong MIX42 logic inputs")
    files = {k: design.pinned(project/"src"/k, h) for k, h in manifest["hdl"].items()}
    units = sorted(k for k in files if k.endswith(".v"))
    check(len(units) == 61 and set(design.ADDED) <= set(units)
          and not set(design.mix.REMOVED).intersection(units), "incomplete OSR3 board")
    # The original fixed miter reads the common Guard42 meter. Its suffix
    # must equal Bank42's old one, and only the camera parent's suffix may
    # follow the new transport prefix. Both parents are pinned by verify().
    def split(parent):
        return design.mix._meter(raw(parent/"src"/design.ENGINE))
    base_prefix, old = split(design.PARENT)
    bank_prefix, bank_meter = split(design.OSR3)
    dim_prefix, dim_meter = split(design.DIM42)
    prefix, candidate = design.mix._meter(files[design.ENGINE])
    check(old == bank_meter and candidate == dim_meter != old and prefix == bank_prefix
          and base_prefix == dim_prefix != prefix and files[design.INIT] == raw(
              design.DIM42/"src"/design.INIT), "incorrect miter or integration boundary")
    design.pinned(meter.base.PARENT/"stubs.v", meter.base.STUBS)
    meta = dict(run=project.name, source=sha(raw(project/"assembly.json")), tools=tools,
                firmware=manifest["firmware"], protocol=manifest["receiver_mode"],
                program=sha(raw(Path(__file__).resolve())), harness=sha(raw(Path(meter.__file__).resolve())),
                meter_before=sha(old), meter_after=sha(candidate), transport=sha(prefix),
                synthetic=True, physical=False, hardware=False, accelerated=True,
                aperture=[4096, 32], new_full_exposures=0, low_light_measured=False)
    return meta, files


def _board(project, files, root):
    src = project/"src"
    rtl = [meter.base.PARENT/"stubs.v", *(src/k for k in sorted(files) if k.endswith(".v"))]
    create(root/"scale.v", SCALE)
    create(root/"board.sv", BOARD)
    compiler = [design.OSS/"bin/iverilog.exe", "-g2012", "-I", src]
    for phase, options, units in (
            ("elaboration", ["-tnull", "-s", meter.base.TOP], rtl),
            ("compile", ["-o", "board.vvp", "-s", "dim42_board_test"], [*rtl, "board.sv"])):
        code, output = meter.execute([*compiler, *options, "scale.v", *units], root)
        create(root/(phase+".log"), output)
        create(root/(phase+".exit"), str(code).encode("ascii"))
        check(code == 0 and output == b"", "MIX42 "+phase+" failed or produced diagnostics")
    code, events = meter.execute([design.OSS/"bin/vvp.exe", "board.vvp"], root)
    create(root/"board.log", events)
    create(root/"exit.txt", str(code).encode("ascii"))
    check(code == 0, "MIX42 top-level simulation failed")


def _events(data):
    m = re.fullmatch(rb"PASS METER 9 54 5\nPASS PRIORITY PARTIAL CANCEL VTS FAULT RESET\n"
                     rb"PASS HANDOFF 84 196\nboard\.sv:(\d+): \$finish called at (\d+) "
                     rb"\(1(ns|ps|fs)\)\n", data.replace(b"\r\n", b"\n"))
    # Icarus can report simulation time in the global precision. Accept
    # only the exact physical time of the unique finish line in this bench.
    check(m and BOARD.count(b"$finish;") == 1
          and int(m[1]) == BOARD[:BOARD.index(b"$finish;")].count(b"\n")+1
          and int(m[2])*{b"ns": 1000000, b"ps": 1000, b"fs": 1}[m[3]] == 1961*1000000,
          "wrong MIX42 handoff trace or duration")


def _binary(path):
    check(path.resolve(strict=True) == path and path.is_file() and path.stat().st_size > 0,
          "missing or redirected board executable")
    h = sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(1024*1024), b""):
            h.update(data)
    return h.hexdigest()


def _entries(root):
    check(root.resolve(strict=True) == root and root.is_dir(), "redirected logic directory")
    return {p.name for p in root.iterdir()}


def _collect(root, meta, files, *, seal=False):
    check(_entries(root) == (_ROOT if seal else _ROOT | {"logic.json"}), "incomplete MIX42 logic set")
    result = dict(meta, formal={})
    for name, negative in CASES:
        wd = root/name
        check(_entries(wd) == _FORMAL, "incomplete miter evidence")
        source = meter.equivalent(files, negative)
        code = int(negative)
        check(raw(wd/"miter.v") == source and raw(wd/"prove.ys") == meter.FORMAL
              and raw(wd/"exit.txt") == str(code).encode("ascii"), "MIX42 miter changed")
        report = meter.formal_report(raw(wd/"proof.log"), code, negative)
        result["formal"][name] = dict(report, miter=sha(source), script=sha(meter.FORMAL))
    check(raw(root/"scale.v") == SCALE and raw(root/"board.sv") == BOARD
          and raw(root/"elaboration.exit") == raw(root/"compile.exit") == raw(root/"exit.txt") == b"0"
          and raw(root/"elaboration.log") == raw(root/"compile.log") == b"",
          "MIX42 elaboration or compile evidence changed")
    events = raw(root/"board.log")
    _events(events)
    result["elaboration"] = dict(rtl=61, diagnostics=sha(b""), stubs=meter.base.STUBS,
                                 scale=sha(SCALE), top=meter.base.TOP)
    result["top"] = dict(test=sha(BOARD), binary=_binary(root/"board.vvp"), log=sha(events),
                         states=84, clock_edges=196, exposure_handovers=6, vts_preemptions=1)
    body = design.dump(result)
    if seal:
        create(root/"logic.json", body)
    check(raw(root/"logic.json") == body, "changed MIX42 logic evidence")
    return dict(result, receipt=sha(body))


def verify(project):
    """Reconstruct both miters and validate the sealed run without executing tools."""
    return _collect(design.folder(project, "logic"), *_inputs(project))


def run(project):
    """Single use. Even an interrupted run cannot be resumed or overwritten here."""
    root = design.folder(project, "logic")
    check(not root.exists(), "MIX42 logic evidence already exists")
    meta, files = _inputs(project)
    root.mkdir()
    for name, negative in CASES:
        wd = root/name
        wd.mkdir()
        meter.formal(files, negative, wd)
    _board(project, files, root)
    check((meta, files) == _inputs(project), "MIX42 source, script or tools changed during simulation")
    return _collect(root, meta, files, seal=True)


if __name__ == "__main__":
    from track_limits import restrict
    restrict()
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("project")
    cli.add_argument("--simulate", action="store_true")
    args = cli.parse_args()
    print((run if args.simulate else verify)(design.run_path(args.project)))
