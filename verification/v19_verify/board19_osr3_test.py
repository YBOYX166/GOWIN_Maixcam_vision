"""Small OSR3 build checks, without a staged project, PDS or a full simulation."""
import argparse
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from unittest.mock import patch
import zlib

import board19_osr3_gate as gate
import board19_osr3_io as pads
import board19_osr3_packets as packets
import board19_osr3_pins as model
import board19_osr3_stage as design
import osr3_codec as codec
import osr3_tx as tx
from board19_pins import check, create, pins, raw, sha
from test_mac import np


def must_reject(fn, reason):
    try:
        fn()
    except ValueError as error:
        check(str(error) == reason, "unrelated rejection: " + str(error))
        return
    raise AssertionError("missed negative control: " + reason)


def synthetic():
    # An in-memory byte test. Distinct low and high nibbles in each half.
    source = tx.raw_words(0, 288)
    pair = b"".join(codec.pack_pair(source, i) for i in range(0, len(source), 14))
    actual = packets.unpack_pairs(pair).tobytes()
    expected = b"".join(source[i:i + 2] + source[i + 4:i + 7] for i in range(0, len(source), 7))
    check(actual == expected, "independent nibble decoder")
    raw_frame = source * 1066 + source[:192 * 7]
    frame = codec.Frame(tx.SEQ, -1, raw_frame, bytes(12792 * 8), bytes(range(64)))
    udp = []
    for i in range(1067):
        last = i == 1066
        header = codec.HEADER.pack(b"OSR3", tx.SEQ, i, 1067, 640, 480, tx.CAL, 99, -1,
                                   zlib.crc32(raw_frame) if last else 0, 30 + last, 6, 9, 5)
        body = frame.certificate + bytes(32) + pair[:864] + bytes(432) if last else bytes(96) + pair
        udp.append(tx.gmii(header + body))
    rows = np.frombuffer(b"".join(udp), "u1").reshape(-1, 1478).copy()
    def decode():
        return packets.decode(rows, tx.SEQ, tx.prefix(), rows[0, 62:74].copy(), True)
    compact, xyz = decode()
    check(compact.tobytes() == expected * 1066 + expected[:192 * 5] and xyz == frame.xyz,
          "regular/tail raster or XYZ truncation")
    def mutate(index, position, xor, reason, fix=True):
        original = rows[index].copy()
        rows[index, position] ^= xor
        if fix:
            rows[index, -4:] = np.frombuffer(zlib.crc32(rows[index, 8:-4]).to_bytes(4, "little"), "u1")
        must_reject(decode, reason)
        rows[index] = original
    for pos in (146, 177, 1042, 1473):
        mutate(-1, pos, 1, "incorrect terminal flag, XYZ count or nonzero tail padding")
    for pos in (58, 59, 60, 61, 79, 80, 81):
        mutate(3, pos, 1, "changed binding, ordinal, profile or version")
    for pos in (74, 77, 78):
        mutate(1, pos, 1, "false terminal, premature frame CRC or inconsistent flags")
    mutate(-1, 1041, 1, "Ethernet FCS", False)
    for bit in (16, 52):
        for token in (0xc0080, 0xe000f, 0xf8000, 0xfffff):
            bad = (token << bit).to_bytes(9, "little")
            must_reject(lambda: packets.unpack_pairs(bad), "reserved 20-bit symbol")
    check(len(packets.decode(rows[:2], tx.SEQ, tx.prefix(), rows[0, 62:74], False)[0]) == 576,
          "partial frame control")
    return dict(packets=1067, pixels=len(compact), negative=23, hardware=False)


def lint(files, benches):
    oss = design.OSS
    env = dict(os.environ, PATH=os.pathsep.join([str(oss / "bin"), str(oss / "lib"), os.environ["PATH"]]))
    stubs = pads.base.profile.PARENT / "stubs.v"
    design.pinned(stubs, pads.original.STUBS)
    # Scratch files exist only during elaboration. Never create the project
    # named by the dry-run path, or a file in a previous build.
    with TemporaryDirectory(prefix="board19_osr3_lint_", dir=design.OUT) as temporary:
        work = Path(temporary)
        for name, body in files.items():
            create(work / name, body)
        def run(cmd, job):
            result = subprocess.run(cmd, env=env, cwd=work, capture_output=True, timeout=120,
                                    creationflags=subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS)
            if result.returncode or result.stderr.strip():
                messages = result.stderr.decode("utf8", errors="replace").splitlines()
                # Diagnostics should never echo an RTL parameter or endpoint.
                lines = [line.split(":")[1:3] for line in messages[:3]]
                raise ValueError(f"{job} exit={result.returncode}, diagnostics={len(messages)}, location={lines}")
            return result.stdout
        compiler = [oss / "bin/iverilog.exe", "-g2012"]
        run([*compiler, "-tnull", "-I", work, "-s", "contest_board_v9", stubs,
             *sorted(work.glob("*.v"))], "board")
        for name in ("hdmi_guard_link", "hdmi_guard_wire_test"):
            create(work / (name + ".sv"), benches[name])
            sources = [work / n for n in (design.BRIDGE, "ms7210_rom_v8.v", "xyz8_v12.v",
                                           design.PACK, design.XYZ, design.MAC, "latency_uart_v9.v", "uart_tx_8n2.v")]
            options = ["-tnull"] if name == "hdmi_guard_link" else ["-o", "boundary.vvp"]
            run([*compiler, *options, "-s", "GRS_INST", "-s", name,
                 pads.base.link.MODEL, *sources, name + ".sv"], name)
        log = run([oss / "bin/vvp.exe", "boundary.vvp"], "quiet boundary").decode("ascii")
        check("14 segments" in pads.base.validate("hdmi_guard_wire_test", log), "quiet boundary count")
    return dict(elaborated=61, quiet_segments=14, full_simulation=False)


def dry_stage():
    """Use only a temporary output root. All signed parent paths remain unchanged."""
    with TemporaryDirectory(prefix="board19_osr3_stage_", dir=design.OUT) as tmp:
        with patch.object(design, "OUT", Path(tmp)):
            project = design.run_path(design.stage(1))
            files, manifest, stimulus = model.fixture(project)
            check(manifest["stimulus"] == sha(stimulus) and all(name + ".cpp" in files for name in model.PROGRAMS),
                  "DVP wrapper generation")
            check(len(pads.inputs(project)[0]) == 8 and len(gate.camera(project)) == 6, "missing controller")
            # Corrupt only the disposable copy. A foreign constraints file
            # must invalidate the assembly before any compiler can run.
            create(project / design.panel.NAME / "unexpected.fdc", b"")
            must_reject(lambda: design.verify(project), "extra, changed or redirected design input")
    return dict(drivers=3, evidence_written=False, rejects_extra_fdc=True)


def test(elaborate=False):
    plan = design.run_path("osr3_guard42_20990101_000000_000000_s1")
    files, manifest = design.source(plan)
    check(all(sha(files[path.name]) == sha(raw(path)) for path in tx.RTL), "bench and DUT differ")
    baseline = design.PARENT / "src"
    harness = pads.benches(files["contest_board_v9.v"], raw(baseline / design.CORE))
    _, trial, _, long = model.prior()
    for key in ("classic.cpp", "servo.cpp"):
        model.adapt(design.pinned(design.PINS / "src" / key, trial["inputs"][key]))
    model.adapt(design.pinned(design.STREAM / "stream.cpp", long["driver"]), True)
    check(sha(pins.stimuli() * 10) == long["predecessor"]["stimulus"], "changed synthetic replay")
    check(len(design.constraints()) == 3 and len(harness) == 8, "missing PLL recipe or I/O test")
    for invalid in (design.BASE, "../osr3_guard42_20990101_000000_000000_s1",
                    "osr3_guard42_20990101_000000_000000_s4"):
        must_reject(lambda: design.run_path(invalid), "OSR3 experiment name")
    for k in ("contest_board_v9.v", "ov5640_dual_init_sync.v", "ov5640_init_rom_v4.v",
              "axial_support_v11.v", "contest_stats_v9.v", "io_v8.fdc", "phy_v8.v"):
        check(files[k] == raw(baseline / k), "rollback owner drift")
    result = dict(inputs=len(manifest["hdl"]), rtl=sum(n.endswith(".v") for n in files),
                  tools=len(design.tools()["digests"]), retained_controls=len(gate.camera(design.PARENT)),
                  driver_scenarios=8, transport=synthetic(), pacing=packets.pacing.expected()[1],
                  simulation=False, route=None, external_pass=None)
    if elaborate:
        result["lint"] = lint(files, harness)
        result["staging"] = dry_stage()
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lint", action="store_true")
    print(json.dumps(test(parser.parse_args().lint), sort_keys=True))
