"""Derive an isolated OSR3/Guard42 project from one signed OSR2 source tree.

Never contact hardware. The only writable destination is a newly allocated
project. Endpoints and projection coefficients remain inside the local RTL.
"""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import re
import struct
import sys

import board19_profile as panel
import stage_osr2_guard as guard
from board19_pins import OUT, change, check, create, raw, sha
from stage_osr import BRIDGE, CORE, NEW, checksum

HERE = Path(__file__).resolve().parent
BASE = "osr2_guard42_20261226_124022_957014_s1"
PARENT = OUT / BASE
PINS = OUT / ("board19_osr2_pins_" + BASE[5:])
STREAM = OUT / ("board19_osr2_stream_" + BASE[5:])
CONTROL = OUT / ("board19_management_" + BASE)
BIT = Path("prj_tasks/pnr_1/generate_bitstream/contest_board_v9.sbit")
RECEIPT = "b597513656d61127735ece009595f7f52eac0c460b94ad8cd8e96a7ef339dc13"
IMAGE = "820ce4dcaca7a81c92c392f0e388e9949df89ee6c506703bad35f382ed2f4fb3"
ASSEMBLY = "cffb0120a42643ccef93c395a5f4c17a9ac8c238f5483487fdf069bfa3e311a6"
STEADY = "d43be56b1191823febe170980440ffe3523e825658ce90c346357411bf55f336"
BUS = "49a98c33859cef5c02c592af56f86af6ec85f8c06358a2d7f63624c8a224d5a8"
ENGINE = "contest_path_v9.v"
QUEUE, MAC, XYZ, PACK = ("osr3_" + name + "_v19.v" for name in ("queue", "mac", "xyz12", "pack"))
ADDED = (QUEUE, MAC, XYZ, PACK)
REMOVED = (CORE, "contest_queue_v10.v", "osr2_mac_v19.v", "osr2_xyz10_v19.v", "osc9_header_v12.v")
PIXELS, LAST_PIXELS, COUNT, TAIL = 288, 192, 1067, 1066
PERIOD, HIGH, BYTES = 2592, 26, 1478
ROUTE = HERE / "route_osr3_guard.ps1"
OSS = Path(os.getenv("PG200_OSS", "D:/cerc01/oss-cad-suite"))
MINGW = Path(os.getenv("PG200_MINGW", "D:/computer/mingw64/bin"))
PDS = Path(os.getenv("PG200_PDS", "D:/PDS_2025.2/PDS_2025.2-ads/bin"))


def dump(record):
    return json.dumps(record, sort_keys=True, indent=2, allow_nan=False).encode("ascii")


def pinned(path, digest):
    body = raw(path)
    check(sha(body) == digest, "source or evidence drift: " + path.name)
    return body


def run_path(name):
    check(re.fullmatch(r"osr3_guard42_\d{8}_\d{6}_\d{6}_s[123]", name), "OSR3 experiment name")
    project = OUT / name
    check(project.resolve() == project, "redirected OSR3 project")
    return project


def folder(project, kind):
    check(project == run_path(project.name) and kind in ("io", "pins", "stream", "receipts"),
          "unexpected evidence root")
    path = OUT / ("board19_osr3_" + kind + "_" + project.name[5:])
    check(path.resolve() == path, "redirected OSR3 evidence")
    return path


def reference():
    receipt = json.loads(pinned(PINS / "qualification.json", RECEIPT))
    pinned(PARENT / "assembly.json", ASSEMBLY)
    pinned(PARENT / BIT, IMAGE)
    check(receipt["run"] == BASE and receipt["source"] == ASSEMBLY and receipt["sha"] == IMAGE
          and receipt["sta"]["hashes"][BIT.as_posix()] == IMAGE
          and receipt["guard42"]["firmware"] == "OSR2_GUARD42"
          and receipt["sta"]["internal_pass"] is True and receipt["external_pass"] is None,
          "unexpected rollback image or evidence")
    return receipt


def prefix(old):
    """Only IPv4/UDP lengths and the IPv4 checksum change."""
    check(len(old) == 50 and checksum(old[22:42]) == 0 and old[24:26] == struct.pack(">H", 1340)
          and old[46:50] == struct.pack(">HH", 1320, 0), "wrong source transport")
    out = bytearray(old)
    out[24:26] = struct.pack(">H", 1452)
    out[46:48] = struct.pack(">H", 1432)
    out[32:34] = bytes(2)
    out[32:34] = struct.pack(">H", checksum(out[22:42]))
    check(checksum(out[22:42]) == 0 and out[:24] == old[:24] and out[34:46] == old[34:46],
          "changed destination or checksum")
    return bytes(out)


def binding(mac):
    old, = re.findall(rb"\.PREFIX\(400'h([a-f0-9]{100})\)", mac)
    new = prefix(bytes.fromhex(old.decode("ascii")))
    terms = re.findall(rb"\.(STEP|ORIGIN_X|ORIGIN_Y|F_B)\(((?:22|32)'d\d+)\)", mac)
    check([k for k, _ in terms] == [b"STEP", b"ORIGIN_X", b"ORIGIN_Y", b"F_B"]
          and all(int(v[4:]) > 0 for _, v in terms), "incomplete projection binding")
    coeff = b",".join(b"." + k + b"(" + value + b")" for k, value in terms)
    return new, b".PREFIX(400'h" + new.hex().encode("ascii") + b")," + coeff


def engine(body, mac):
    _, params = binding(mac)
    header = b"contest_queue_v10 #(.W(W),.H(H),.AW(5),"
    new = b"osr3_queue_v19 #(.W(W),.H(H),.AW(5),.PERIOD(2592),.HIGH(26),\n        " + params + b",\n        "
    out = change(body, header, new)
    check(b".EPOCH(V9_CFG_EPOCH),.CAL_ID(V9_WIRE_ID)," in out
          and b".CALIBRATED(V9_WIRE_ID!=0),.SWAP(V9_SWAP)) outq(" in out
          and b"clk,rst,launch,commit,cancel,tid,tphase,axis_send,axis_first,axis_last,axis_data,certificate," in out
          and out.count(b"axial_support_v11 #") == 1, "queue must follow the existing E98 pipeline")
    return out


def bridge(body):
    first = body.index(b"module hdmi_guard_tx(")
    last = body.index(b"endmodule", first)
    unit = change(body[first:last], b"pos==1366 && terminal", b"pos==1478 && terminal")
    for offset, src, dst in ((53, "32", "33"), (59, "ff", "2a"), (60, "05", "04"), (61, "00", "2b")):
        def marker(value):
            return f"{offset}:terminal<=terminal && octet==8'h{value};".encode("ascii")
        unit = change(unit, marker(src), marker(dst))
    flag = b"78:terminal<=terminal && octet[0];"
    unit = change(unit, flag, flag + b"""
                    79:terminal<=terminal && octet==8'd6;
                    80:terminal<=terminal && octet==8'd9;
                    81:terminal<=terminal && octet==8'd5;""")
    check(b"58:terminal<=terminal && octet==8'h04;" in unit and b"52:terminal<=terminal && octet==8'h52;" in unit,
          "OSR3 guard marker")
    return body[:first] + unit + body[last:]


def constraints():
    files = {name: pinned(PARENT / panel.NAME / name, value) for name, value in panel.PROFILE.items()}
    fdc = raw(PARENT / "src/io_v8.fdc")
    check(fdc == raw(panel.PARENT / "src/io_v8.fdc") and files["panel.fdc"].startswith(fdc + b"\n")
          and b"-report_io_datasheet" in files["run.tcl"] and panel.STAMP.encode() in files["run.tcl"],
          "panel constraints or timing table changed")
    return files


def scripts():
    local = sorted(HERE.glob("board19_osr3*.py")) + [ROUTE, HERE / "osr3_tx.py", HERE / "osr3_codec.py",
             HERE / "osr3_tx_mac.sv", HERE / "osr3_tx_queue.sv", HERE / "osr3_regression.py"]
    local += [HERE / (name + ".py") for name in (
        "stage_osr", "stage_osr2", "stage_osr2_guard", "board19_pins", "board19_profile",
        "board19_gate", "board19_packets", "board19_io", "board19_pacing", "board19_external",
        "board19_osr2_audit", "board19_osr2_guard_boundary", "board19_osr2_guard_gate",
        "board19_osr2_guard_pins", "board19_osr2_guard_support", "board19_osr2_startup",
        "board19_osr2_wake", "board19_osr2_epoch", "board19_osr2_fault_uart",
        "board19_osr2_boot_servo", "board19_management", "test_mac")]
    check(len({p.name for p in local}) == len(local), "ambiguous verifier set")
    return {p.name: sha(raw(p)) for p in local}


def tools():
    # Hash executables without starting them. Capture the runtime sources
    # compiled into each Verilator model and the exact DDR primitive too.
    import board19_io as io
    import numpy as np
    check(OSS.resolve() == io.link.OSS.resolve(), "different tool trees for DDR and DVP tests")
    files = [Path(sys.executable), PDS / "pds_shell.exe", io.link.MODEL, OSS / "lib/ivl/ivl.exe",
             *(OSS / "bin" / name for name in ("iverilog.exe", "vvp.exe", "verilator_bin.exe")),
             *(MINGW / name for name in ("g++.exe", "as.exe", "ld.exe")),
             *(OSS / "share/verilator/include" / name for name in (
                 "verilated.h", "verilated.cpp", "verilated_threads.cpp"))]
    check(len({path.name for path in files}) == len(files), "ambiguous tool names")
    return dict(digests={path.name: sha(raw(path)) for path in files},
                python=sys.version, numpy=np.__version__)


def source(project, tool_digest=None):
    check(project == run_path(project.name), "wrong project root")
    reference()
    previous = guard.verify(PARENT)
    files = {key: raw(PARENT / "src" / key) for key in previous["hdl"]}
    before = {name: sha(body) for name, body in files.items()}
    check(before == previous["hdl"], "modified Guard42 source")
    files["depth_profile.vh"] = change(files["depth_profile.vh"], (PARENT / "src").as_posix().encode(),
                                       (project / "src").as_posix().encode(), 2)
    files[ENGINE] = engine(files[ENGINE], files[CORE])
    files[BRIDGE] = bridge(files[BRIDGE])
    for key in REMOVED:
        del files[key]
    for key in ADDED:
        data = raw(NEW / key)
        check(re.findall(rb"(?m)^module +(\w+)", data).count(key[:-2].encode()) == 1,
              "missing or duplicate transport module: " + key)
        files[key] = data
    after = {name: sha(body) for name, body in files.items()}
    check(set(after) - set(before) == set(ADDED) and set(before) - set(after) == set(REMOVED)
          and {k for k in before.keys() & after.keys() if before[k] != after[k]} ==
          {ENGINE, BRIDGE, "depth_profile.vh"} and sum(k.endswith(".v") for k in files) == 61
          and files["io_v8.fdc"] == raw(panel.PARENT / "src/io_v8.fdc"),
          "unrelated change to physical or depth pipeline")
    manifest = dict(run=project.name, seed=int(project.name[-1]), hdl=after, parent=BASE,
                    toolchain=tool_digest or sha(dump(tools())),
                    parent_source=ASSEMBLY, parent_receipt=RECEIPT, rollback_sha=IMAGE,
                    sources=scripts(), constraints=panel.PROFILE, firmware="OSR3_GUARD42",
                    receiver_mode="OSR3", version=5, calibration_epoch=99, raw_pixel_crc_stride=7,
                    samples=PIXELS, tail_samples=LAST_PIXELS, pairs_per_slot=144, tail_pairs=96,
                    packet_count=COUNT, xyz_slots=12792, slot_ticks=PERIOD, high_water=HIGH,
                    guard42=True, experimental=True, programmed=False, external_pass=None)
    return files, manifest


def verify(project):
    files, manifest = source(project, sha(raw(project / "tools.json")))
    check(raw(project / "assembly.json") == dump(manifest), "changed OSR3 assembly")
    for root, expected in ((project / "src", files), (project / panel.NAME, constraints())):
        check(root.resolve(strict=True) == root and {p.name: raw(p) for p in root.iterdir()} == expected,
              "extra, changed or redirected design input")
    return manifest


def tool_check(project):
    record = raw(project / "tools.json")
    check(record == dump(tools()), "changed toolchain")
    return sha(record)


def stage(seed):
    project = run_path(f"osr3_guard42_{datetime.now():%Y%m%d_%H%M%S_%f}_s{seed}")
    tool_set = tools()
    files, manifest = source(project, sha(dump(tool_set)))
    profile = constraints()
    project.mkdir()
    for root, items in ((project / "src", files), (project / panel.NAME, profile)):
        root.mkdir()
        for name, body in items.items():
            create(root / name, body)
    create(project / "assembly.json", dump(manifest))
    create(project / "tools.json", dump(tool_set))
    verify(project)
    tool_check(project)
    return project.name


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--stage", type=int, choices=(1, 2, 3))
    group.add_argument("--verify")
    args = p.parse_args()
    if args.stage:
        print(stage(args.stage))
    else:
        target = run_path(args.verify)
        tool_check(target)
        print(verify(target)["run"])
