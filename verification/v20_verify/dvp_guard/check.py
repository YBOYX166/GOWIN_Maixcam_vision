"""Small dual-clock tests only. Run with Python 3.10+ from any directory."""
import argparse
import binascii
import os
from pathlib import Path
import shutil
import subprocess
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
HW = HERE.parents[2] / "hardware/pds_board_vga64/contest_v20/dvp_guard"
sys.path.insert(0, str(HW))
import stage
from decode import decode

OUT = stage.OUT
BOARD = stage.BOARD
OSS = Path(os.environ.get("PG200_OSS") or os.environ.get("OSS_CAD_SUITE")
           or "D:/cerc01/oss-cad-suite")
ENV = dict(os.environ, TEMP=str(OUT), TMP=str(OUT), TMPDIR=str(OUT))
if (OSS / "bin").is_dir():
    ENV["PATH"] = os.pathsep.join([str(OSS / "lib"), str(OSS / "bin"), ENV["PATH"]])


def run(tool, arguments, timeout=40):
    executable = shutil.which(tool, path=ENV["PATH"])
    if not executable:
        raise SystemExit(f"{tool} not found. Set PG200_OSS or PATH.")
    args = [executable, *map(str, arguments)]
    completed = subprocess.run(args, cwd=OUT, env=ENV, capture_output=True, timeout=timeout)
    err = completed.stderr.decode("utf-8", "replace")
    out = completed.stdout.decode("utf-8", "replace")
    if completed.returncode:
        raise RuntimeError(f"{tool} failed\n{out[-2000:]}\n{err[-2000:]}")
    if err:
        print(err.rstrip(), file=sys.stderr)
    return out


def simulate(top, key, files, params=None, timeout=40):
    obj = OUT / (key + ".vvp")
    options = [f"-P{top}.{k}={v}" for k, v in (params or {}).items()]
    run("iverilog", ["-g2012", "-Wall", "-Wno-timescale", "-s", top, "-o", obj,
                     *options, HERE / (top + ".sv"), *files])
    result = run("vvp", ["-n", obj], timeout)
    stage.emit(OUT / (key + ".log"), result)
    passes = [line for line in result.splitlines() if line.startswith("PASS ")]
    if len(passes) != 1:
        raise RuntimeError(f"{key}: no unique PASS")
    print(passes[0], flush=True)
    return result


def camera(files, registered, width, height, phase, full=0, fast=0):
    reference = [BOARD / "depth_v9/camera_lines_v9.v", BOARD / "depth_v9/line_pair_v9.v",
                 BOARD / "contest_live_v9/pair_boundary_v9.v"]
    simulate("tb_dvp_guard", f"eyes_{registered}_{width}_{height}_{phase}_{fast}",
             [*files, *reference],
             dict(REG_IN=registered, W=width, H=height, PHASE=phase, GOOD_ONLY=full, FAST=fast),
             timeout=240 if full else 80)


def uart_check(snapshot):
    result = simulate("tb_dvp_uart", "uart", [HW / "dvp_abort_v20.v",
                      OUT / "overlay_2/latency_uart_v9.v", snapshot / "uart_tx_8n2.v"])
    raw = bytes(int(line.split()[1], 16) for line in result.splitlines() if line.startswith("BYTE "))
    if len(raw) != 68 or binascii.crc_hqx(raw[20:42], 0xffff) != int.from_bytes(raw[42:44], "little"):
        raise ValueError("query CRC or stream length")
    pkt = raw[44:]
    obj = decode(pkt)
    expected = dict(id=0x12345678, x=0, y=236, overrun=True,
                    left=dict(row=236, bytes=1279, previous_href=1, href=0, reasons=["odd", "short"]),
                    right=dict(row=236, bytes=1280, previous_href=1, href=0, reasons=[]),
                    cause=["malformed", "lv", "rv", "le", "lb"], core=["valid"])
    if obj != expected:
        raise ValueError(f"decoded C2 differs: {obj}")
    for i in range(24):
        bad = bytearray(pkt)
        bad[i] ^= 1
        try:
            decode(bad)
        except ValueError:
            continue
        raise ValueError(f"accepted corruption at byte {i}")
    stage.emit(OUT / "synthetic_c2.hex", pkt.hex() + "\n")
    print("PASS C2 decode, CRC and 24 single-byte corruptions", flush=True)


def integration(snapshot):
    # -i intentionally omits the depth engine, PHY, and vendor primitives.
    # Check only the edited interfaces. The dual-clock tests above use no -i.
    for mode in (0, 1, 2):
        changed = stage.overlay(mode, snapshot)
        if not mode:
            for path in changed:
                if path.read_text(encoding="utf-8") != stage.source(snapshot, path.name):
                    raise ValueError("mode 0 changed the baseline")
        files = [snapshot / x for x in ["pair_boundary_v9.v", "uart_tx_8n2.v",
                 "camera_lines_v9.v", "line_pair_v9.v", "grid_boot_v9.v", "io_clocks_v8.v",
                 "stereo_vision_top.v", "rect_join_v6.v", "frontier_locator_v10.v"]]
        run("iverilog", ["-g2012", "-tnull", "-i", "-s", "contest_board_v9", "-I", snapshot,
                         "-f", changed[-1].parent / "overlay.f", *files])
    print("PASS modes 0/1/2, partial top interface elaboration", flush=True)
    uart_check(snapshot)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vga", action="store_true", help="also compare a complete 640x480 stereo frame")
    parser.add_argument("--integration", action="store_true", help="check pinned snapshot and exact UART")
    parser.add_argument("--snapshot", type=Path, default=stage.SNAPSHOT)
    args = parser.parse_args()
    modules = stage.modules()
    simulate("tb_dvp_causes", "causes", modules)
    if args.integration:
        integration(args.snapshot.resolve())
    for registered in (0, 1):
        camera(modules, registered, 48, 6, 2)
        camera(modules, registered, 48, 6, 3, fast=1)
        camera(modules, registered, 640, 6, 4, fast=1)
    if args.vga:
        camera(modules, 1, 640, 480, 2, full=1)
