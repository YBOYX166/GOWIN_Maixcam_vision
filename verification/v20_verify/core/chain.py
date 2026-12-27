"""Isolated dual-DVP to GMII fixture. No bitstream or device operations."""
import argparse
import json
import os
import re
import subprocess
from pathlib import Path

from run import HD, OUT, SUITE, ENV, TOP, command, require, select_sources, sha, write

DUT = "hd_timing_v20"
PDS = Path(os.environ.get("PDS_SHELL", "D:/PDS_2025.2/PDS_2025.2-ads/bin/pds_shell.exe"))
CLOCKS = {"clk": 18.518, "pclk_a": 10.416, "pclk_b": 10.416, "tx": 8.0}
SEED = 2
PROFILES = ("reference", "warp32", "rgb32", "fast32", "y8")


def changed(body, key, value):
    require(body.count(key) == 1, "profile marker " + str(key))
    return body.replace(key, value)


def files(profile="reference"):
    inputs = select_sources()
    for name in ("hd_dvp_rows_v20", "hd_ingress_v20", "pair_timestamp_v6"):
        inputs[name + ".v"] = (HD / "fpga_sys" / (name + ".v")).read_bytes()
    for name in ("osh4_crc40_v20", "osh4_mac_v20", "osh4_stream_v20"):
        inputs[name + ".v"] = (HD / "pds_board_vga64/contest_v20" / (name + ".v")).read_bytes()
    inputs[DUT + ".v"] = (HD / "pds_championship" / (DUT + ".v")).read_bytes()
    require(len(inputs) == 31 and TOP + ".v" in inputs, "unexpected source roster")
    require(profile in PROFILES, "unknown HD configuration")
    if profile != "reference":
        inputs["hd_grid_guard_v20.v"] = (HD / "fpga_sys/hd_grid_guard_v20.v").read_bytes()
        # Adapt the V10 wrapper in staging only. No edit to common VGA or
        # sign-off sources. The underlying v9 CRC loader remains intact.
        inputs["stereo_vision_top.v"] = changed(
            inputs["stereo_vision_top.v"], b"grid_commit_v9 #(.IMG_W(IMG_W),",
            b"hd_grid_guard_v20 #(.BUF_ROWS(BUF_ROWS),.LOOKAHEAD_Y(LOOKAHEAD_Y),"
            b".LOOKBACK_Y(LOOKBACK_Y),.IMG_W(IMG_W),")
        top = changed(inputs[DUT+".v"], b".GRID_CRC(32'h16742aa7),.GRID_ID(32'h7f200020)",
                      b".BUF_ROWS(32),.LOOKAHEAD_Y(12),.LOOKBACK_Y(12),"
                      b".GRID_CRC(32'h3fdd0e2f),.GRID_ID(32'h7f200021)")
        top = changed(top, b"94.5 MHz", b"94.4 MHz")
        if profile in ("rgb32", "fast32"):
            top = changed(changed(top, b".FMT(2)", b".FMT(1)"), b"YUYV", b"RGB565")
        if profile == "y8":
            top = changed(changed(top, b".FMT(2)", b".FMT(0)"), b"94.4 MHz YUYV", b"59.2 MHz Y8")
        if profile in ("fast32", "y8"):
            # After a lost final row the ingress only has the vertical
            # blanking interval to recover. Restrict this to the streaming
            # DVP profile. Unpaced DDR fixtures keep the original timeout.
            top = changed(top, b".BUF_ROWS(32)", b".IDLE_LIMIT(16384),.BUF_ROWS(32)")
        inputs[DUT+".v"] = changed(top, b"right source x+1.", b"right x+1, both y=11+31*y/32.")
    return inputs


def constraints():
    lines = ["# Digital timing fixture. No physical output or pad delay contract."]
    for name, ns in CLOCKS.items():
        lines.append(f"create_clock -name {{{name}}} [get_ports {{{name}}}] -period {{{ns:.3f}}}")
    groups = " ".join(f"-group [get_clocks {{{name}}}]" for name in CLOCKS)
    lines.append("set_clock_groups -asynchronous " + groups)
    # Anchor sensor inputs at the repository's DVP pin locations. The
    # fixture supplies two external timing clocks, without a production PLL.
    mapping = {"clk": "clk"}
    for i, letter in enumerate("ab", 1):
        for src, dst in (("pclk", "pclk_"), ("vsync", "vs_"), ("href", "href_")):
            mapping[f"cam{i}_{src}"] = dst + letter
        for bit in range(8):
            mapping[f"cam{i}_data[{bit}]"] = f"{letter}[{bit}]"
    pins = (HD / "pds_board_vga64/io_v8/io_v8.fdc").read_text(encoding="utf-8-sig")
    for old, new in mapping.items():
        relevant = [row for row in pins.splitlines() if "{p:" + old + "}" in row]
        require(sum("PAP_IO_LOC" in row for row in relevant) == 1, "pin map " + old)
        lines.extend(row.replace("{p:" + old + "}", "{p:" + new + "}") for row in relevant)
    return "\n".join(lines) + "\n"


def recipe(src, names):
    add = "\n".join(f"add_design {{{(src / n).as_posix()}}}" for n in names)
    return f"""set work [file dirname [info script]]
cd $work
create_project digital.pds -project_type rtl -force -syn_tool ads -in_process
set_arch -family Logos2 -device PG2L200H -speedgrade -6 -package FBB676
{add}
add_constraint {{{(src / 'hd.fdc').as_posix()}}}
compile -top_module {DUT}
synthesize -ads -fanout_guide 32
dev_map
place -gplace_seed {SEED}
route
route_optimize
report_timing
puts "HD20 DIGITAL PNR COMPLETE"
"""


def stage(d, profile):
    inputs = files(profile)
    src = d / "src"
    src.mkdir(parents=True)
    for name, body in inputs.items():
        write(src / name, body)
    write(src / "hd.fdc", constraints())
    write(d / "route.tcl", recipe(src, inputs))
    record = dict(bitstream=False, board=False, synthetic=True, profile=profile,
                  grid="right x+1" + (", both y=11+31*y/32" if profile != "reference" else ""),
                  clocks=CLOCKS, seed=SEED, top=DUT,
                  sources={p.name: sha(p.read_bytes()) for p in sorted(src.iterdir())},
                  script=sha((d / "route.tcl").read_bytes()))
    write(d / "sources.json", json.dumps(record, indent=2))
    env = dict(ENV, PATH=os.pathsep.join([str(SUITE / "lib"), str(SUITE / "bin"), ENV["PATH"]]))
    command([SUITE / "bin/iverilog.exe", "-g2012", "-Wall", "-tnull", "-s", DUT,
             *inputs], src, d / "elaborate.log", env=env)
    flags = ["-Wno-" + n for n in "WIDTH CASEINCOMPLETE UNSIGNED CMPCONST UNUSED "
             "DECLFILENAME BLKSEQ LATCH PINMISSING".split()]
    command([SUITE / "bin/verilator_bin.exe", "--lint-only", "--top-module", DUT,
             *flags, *inputs], src, d / "lint.log")
    print("PASS dual-DVP/SGM/ZNCC/OSH4 elaboration", d)


def verify_stage(d):
    manifest = json.loads((d / "sources.json").read_bytes())
    profile = manifest.get("profile", "reference")
    src = d / "src"
    require(manifest["sources"] == {p.name: sha(p.read_bytes()) for p in sorted(src.iterdir())}
            and manifest["script"] == sha((d / "route.tcl").read_bytes())
            and (d / "route.tcl").read_text() == recipe(src, files(profile))
            and (src / "hd.fdc").read_text() == constraints(), "staged source or constraints changed")
    return profile


def route(d):
    verify_stage(d)
    check = """$ErrorActionPreference='Stop'
if(Get-Process -Name pds_shell -ErrorAction SilentlyContinue){throw 'PDS in use'}
$os=Get-CimInstance Win32_OperatingSystem
if($os.FreeVirtualMemory -lt 5MB -or $os.FreePhysicalMemory -lt 1MB){throw 'insufficient memory'}
if((Get-PSDrive D).Free -lt 10GB){throw 'insufficient disk'}"""
    command(["powershell.exe", "-NoProfile", "-Command", check], d, d / "resources.log", env=os.environ)
    command([PDS, "-file", (d / "route.tcl").as_posix()], d, d / "route.log",
            env=os.environ, timeout=14400)
    require(b"HD20 DIGITAL PNR COMPLETE" in (d / "route.log").read_bytes(), "PDS exited early")
    print("PDS finished. Run timing.py for the actual timing result.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("step", choices=("stage", "route"))
    cli.add_argument("--name", default="chain")
    cli.add_argument("--profile", choices=PROFILES)
    args = cli.parse_args()
    require(re.fullmatch(r"[a-zA-Z0-9_]{1,32}", args.name), "stage name")
    folder = OUT / args.name
    require(folder.resolve() == folder, "indirect output")
    if args.step == "stage":
        stage(folder, args.profile or "reference")
    else:
        if args.profile:
            require(args.profile == verify_stage(folder), "unexpected staged profile")
        route(folder)
