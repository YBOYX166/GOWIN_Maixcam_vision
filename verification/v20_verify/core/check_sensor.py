"""Small pin and phase tests on actual staged RGB565 HD controller sources."""
from __future__ import annotations
import argparse
import json
import os
import re

import sensor
import sensor_y8
from run import HERE, SUITE, ENV, OUT, command, require, sha, write

BOOT = "tb_camera_sccb_v10"
PHASE = "tb_hd_phase_v20"


def edit(text, before, after):
    require(text.count(before) == 1, "sensor pin marker " + before[:30].decode())
    return text.replace(before, after)


def bench(mode, camera=sensor):
    # The V10 peer implements two wired SCCB buses with VSYNC-latched
    # registers. Reuse the V19 boot monitor with HD clock expectations.
    fixture = sensor.normalize(HERE.parents[1]/"v10_verify/tb_camera_sccb_v10.sv")
    tb = fixture.split(b"    task issue(", 1)[0]
    tb = edit(tb, b"    ov5640_dual_init_sync #(.FRAME_SYNC(1)",
              f"    wire boot_fault;\n    hd_init_v20 #(.MODE({mode}),.FRAME_SYNC(1)".encode())
    tb = edit(tb, b".clk(clk),.rst(rst),", b".clk(clk),.rst(rst),.startup_fault(boot_fault),")
    tb = edit(tb, b".err_flags(errs),\n        .ev_apply(apply),.ev_e(ne),.ev_g(ng),.locked_e(le),.locked_g(lg));",
              b".err_flags(errs));")
    tb = edit(tb, b"    reg [7:0] live[1:2][0:9];", b"""    reg [7:0] live[1:2][0:9];
    assign le={live[1][0][3:0],live[1][1],live[1][2]};
    assign lg={live[1][3][1:0],live[1][4]};""")
    tb = edit(tb, b"            k=slot(sub);\n            if(sub==",
              b"            watch_write(bus,sub,value);\n            k=slot(sub);\n            if(sub==")
    tb = edit(tb, b"else if(sub==16'h300b)tx=8'h40;", b"""else if(sub==16'h300b)tx=8'h40;
                            else if(boot_reads[bus]<45)watch_read(bus,sub,tx);""")
    tb = edit(tb, b"tx=live[bus][k];", b"""tx=live[bus][k];
                                if(k==9 && bus==2 && wrong_runtime_vts)tx=tx^1;""")
    tb = edit(tb, b"            rst=0;wait(done);@(negedge clk);",
              b"            init_peer();rst=0;wait(done);@(negedge clk);\n"
              b"            if(test_case!=0)check_fault();else")
    tb = edit(tb, b"le!==15680 || lg!==248", b"""le!==11936 || lg!==248 ||
               {live[2][0],live[2][1],live[2][2]}!==24'd11936 ||
               {live[2][3],live[2][4]}!==16'd248""")
    peer, tail = sensor.normalize(sensor.V19/"speed48_sccb.svh").split(b"    task automatic change_vts", 1)
    peer = edit(peer, b"16'h3036]!==8'h38",
                f"16'h3036]!==8'h{camera.profile(mode)['multiplier']:02x}".encode())
    tail = tail.replace(b"985", b"751").replace(b"984", b"750").replace(b"992", b"782")
    tail = tail.replace(b"PASS speed48 SCCB", f"PASS hd{mode} SCCB".encode())
    anchor = b"    function integer slot("
    return edit(tb, anchor, peer + anchor) + b"    task automatic change_vts" + tail


def verify(d, modes):
    camera = sensor_y8 if modes == [3] else sensor
    require(camera is sensor_y8 or 3 not in modes, "separate the Y8 source set")
    files = camera.sensor_sources()
    env = dict(ENV, PATH=os.pathsep.join([str(SUITE/"lib"), str(SUITE/"bin"), ENV["PATH"]]))
    tools = SUITE/"bin"
    d.mkdir(parents=True)
    summary = dict(synthetic=True, board=False, sources={k: sha(v) for k, v in files.items()}, modes={})
    for mode in modes:
        work = d / str(mode)
        work.mkdir()
        for name, body in files.items():
            write(work/name, body)
        sccb, phase = bench(mode, camera), (HERE/(PHASE+".sv")).read_bytes()
        if mode == 3:
            sccb = sensor_y8.bench(sccb)
            phase = edit(phase, b"CLK10=MODE==0 ? 864:944", b"CLK10=1184")
        write(work/(BOOT+".sv"), sccb)
        write(work/(PHASE+".sv"), phase)
        write(work/"speed48_write.hex", "".join(f"{w:06x}\n" for w in camera.sequence(mode)))
        write(work/"speed48_read.hex", "".join(f"{r:04x}\n" for r in camera.READS))
        summary["modes"][mode] = camera.profile(mode)
        for top in ("hd_sensor_v20", PHASE, BOOT):
            args = [tools/"iverilog.exe", "-g2012", "-s", top]
            if top != BOOT:
                args.extend(["-P", f"{top}.MODE={mode}"])
            if top == "hd_sensor_v20":
                args.append("-tnull")
            else:
                args.extend(["-o", top+".vvp", top+".sv"])
            command([*args, *files], work, work/(top+".log"), env, 60)
            if top == "hd_sensor_v20":
                continue
            log = work/(top+".txt")
            command([tools/"vvp.exe", top+".vvp"], work, log, env, 90)
            body = log.read_text()
            require("PASS " in body and "FATAL" not in body and "ERROR" not in body,
                    "sensor proof missing")
            if top == BOOT:
                require(body.count("REJECT startup") == 2, "missing pin faults")
            print(body, flush=True)
            summary["modes"][mode][top] = sha(log.read_bytes())
    write(d/"receipt.json", json.dumps(summary, sort_keys=True, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--name", default="sensor")
    cli.add_argument("--modes", type=int, choices=range(4), nargs="+", default=list(sensor.MODES))
    args = cli.parse_args()
    run = OUT/args.name
    require(re.fullmatch(r"[a-zA-Z0-9_]{1,32}", args.name) and run.resolve() == run, "run folder")
    verify(run, args.modes)
