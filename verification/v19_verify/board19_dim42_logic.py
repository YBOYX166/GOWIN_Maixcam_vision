"""Equivalence at the signed DVP boundary and short actual-board RTL handoffs."""
import argparse
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

import board19_dim42_stage as design
import board19_gate as base
import board19_osr3_pins as digital
from board19_pins import check, change, create, raw, sha, pins

FORMAL = b"""read_verilog -sv miter.v
proc
flatten fixed_old fixed_new
opt
miter -equiv -flatten fixed_old fixed_new reset_check
sat -prove trigger 0 -seq 2 -set-at 1 in_rst 1 -set-at 2 in_rst 0 -prove-skip 1 reset_check
equiv_make fixed_old fixed_new comparison
hierarchy -check -top comparison
equiv_simple
equiv_induct -seq 1
equiv_status -assert
"""

WRAPPER = b"""
module fixed_KIND(input clk,rst,launch,cancel,fire,eol,commit,permit,
    input [7:0] l,r, output pause,apply, output [19:0] next_e, output [9:0] next_g,
    output [15:0] y_l,y_r, output [7:0] sat_l,sat_r,decision,count);
    EXPOSURE
    GAIN
    meter_KIND m(clk,rst,launch,cancel,fire,eol,commit,l,r,exp_q4,gain_q4,permit,
                 pause,apply,next_e,next_g,y_l,y_r,sat_l,sat_r,decision,count);
endmodule
"""


def equivalent(files, negative):
    _, trial, _, _ = digital.prior()
    shell = design.pinned(design.PINS/"src"/pins.HARN, trial["inputs"][pins.HARN])
    exposure, gain = b"wire [19:0] exp_q4=4096;", b"wire [9:0] gain_q4=32;"
    check(all(shell.count(token) == 1 for token in
              (exposure, gain, b"contest_path_v9 engine(", b"exp_q4,gain_q4,stream_ok && vts_ready && !vts_req,"))
          and b"ov5640_dual_init_sync" not in shell, "DVP initial conditions changed")
    if negative:
        exposure, gain = b"wire [19:0] exp_q4=15680;", b"wire [9:0] gain_q4=248;"
    inputs = [files["highlight_v11.v"]]
    for label, src in ((b"old", raw(design.PARENT/"src"/design.ENGINE)), (b"new", files[design.ENGINE])):
        meter = src[src.index(design.METER):]
        check(meter.count(b"endmodule") == 1, "non-isolated meter")
        inputs += [change(meter, b"module exposure_meter_v10", b"module meter_" + label),
                   WRAPPER.replace(b"KIND", label).replace(b"EXPOSURE", exposure).replace(b"GAIN", gain)]
    return b"\n".join(inputs)


def execute(args, work, timeout=180):
    p = subprocess.run(args, cwd=work, env=design.environment(work), timeout=timeout,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       creationflags=subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS)
    return p.returncode, p.stdout


def formal_report(data, code, negative):
    matches = re.findall(rb"Of those cells (\d+) are proven and (\d+) are unproven", data)
    check(len(matches) == 1 and data.count(b"SAT proof finished") == 1, "incomplete Yosys report")
    good, bad = map(int, matches[-1])
    if negative:
        check(code == 1 and (good, bad) == (557, 1) and b"SAT proof finished - model found: FAIL!" in data
              and b"ERROR: Found 1 unproven $equiv cells" in data and b"\\m.grow_gold \\m.grow_gate" in data,
              "old-ceiling counterexample not detected")
    else:
        check(code == 0 and (good, bad) == (558, 0) and b"Equivalence successfully proven!" in data
              and b"SAT proof finished - no model found: SUCCESS!" in data
              and b"Proof for induction step holds." in data,
              "signed DVP meter is not equivalent")
    return dict(proven=good, unproven=bad, negative=negative, log=sha(data))


def formal(files, negative, directory):
    source = equivalent(files, negative)
    create(directory/"miter.v", source)
    create(directory/"prove.ys", FORMAL)
    code, data = execute([design.OSS/"bin/yosys.exe", "-Q", "-T", "-s", "prove.ys"], directory)
    create(directory/"proof.log", data)
    create(directory/"exit.txt", str(code).encode("ascii"))
    return formal_report(data, code, negative)


def rtl(src):
    stubs = base.PARENT/"stubs.v"
    design.pinned(stubs, base.STUBS)
    units = sorted(src.glob("*.v"))
    check(len(units) == 62, "incomplete top-level model")
    return [design.OSS/"bin/iverilog.exe", "-g2012", "-I", src], [stubs, *units]


def elaborate(src, work):
    cmd, units = rtl(src)
    code, log = execute([*cmd, "-tnull", "-s", base.TOP, *units], work)
    check(code == 0 and not log.strip(), "full board elaboration failed or produced warnings")
    return dict(rtl=62, diagnostics=sha(log), stubs=base.STUBS)


def board_command(src, compile_only):
    cmd, units = rtl(src)
    mode = ["-tnull"] if compile_only else ["-o", "board.vvp"]
    return [*cmd, *mode, "-s", "dim42_board_test", *units, "board.sv"]

# Preserve the entire integrated board. Synthetic states abbreviate POR, bus
# completion and the 196608 samples of each ROI. No force is applied to the
# meter decisions, VTS priority mux, top-level admission or gain registers.
BOARD = br"""
module dim42_board_test;
    reg clk=0,rstn=0,finish_frame=0,correction=0,badline=0,cancel_frame=0;
    always #5 clk=~clk;
    tri1 [2:1] scl,sda;
    tri1 hs,hd,md;
    wire ca,cb;
    contest_board_v9 dut(.clk(clk),.rstn(rstn),.key(1'b1),.uart_rx(1'b1),
        .cam1_pclk(1'b0),.cam2_pclk(1'b0),.cam1_data(8'b0),.cam2_data(8'b0),
        .cam1_vsync(1'b0),.cam2_vsync(1'b0),.cam1_href(1'b0),.cam2_href(1'b0),
        .cam1_reset(ca),.cam2_reset(cb),.i2c_scl(scl),.i2c_sda(sda),
        .hd_scl(hs),.hd_sda(hd),.mdio(md));
    integer i,cycles=0,serial=0;
    always @(negedge clk)begin
        cycles=cycles+1;
        if(cycles>600)$fatal(1,"hang");
    end
    task start;
        input [9:0] g;
        input [19:0] e;
        begin
            finish_frame=0;correction=0;badline=0;cancel_frame=0;
            rstn=0;repeat(3) @(negedge clk);
            if(ca!==0 || cb!==0 || dut.adjust!==0 || dut.pause!==0)$fatal(1,"reset");
            rstn=1;repeat(5) @(negedge clk);
            dut.cam_por=20'h80000;
            dut.u_init.st=dut.u_init.S_DONE;
            dut.u_init.ae_locked=1;dut.u_init.flip_verified=1;
            dut.u_init.cam1_ok=1;dut.u_init.cam2_ok=1;dut.u_init.init_done=1;
            dut.u_init.vts_failed=0;dut.u_init.err_flags=0;dut.u_init.startup_fault=0;
            {dut.u_init.ae_e0,dut.u_init.ae_e1,dut.u_init.ae_e2}={4'd0,e};
            {dut.u_init.ae_g0,dut.u_init.ae_g1}={6'd0,g};
            #1;
            if(ca!==1 || cb!==1 || dut.engine.allow!==1 || dut.engine.meter_permit!==1 ||
               dut.exp_q4!==e || dut.gain_q4!==g)$fatal(1,"top status or exposure wiring");
        end
    endtask
    task frame;
        input integer l;
        input integer r;
        input integer samples;
        input expect_request;
        begin
            dut.engine.meter.collecting=1;
            dut.engine.meter.used=samples;
            dut.engine.meter.sum_l=samples*l;
            dut.engine.meter.sum_r=samples*r;
            dut.engine.meter.clip_l=0;dut.engine.meter.clip_r=0;
            finish_frame=1;
            @(negedge clk);finish_frame=0;#1;
            if(dut.pause!==expect_request || dut.adjust!==expect_request ||
               dut.engine.allow===expect_request || dut.engine.allow===1'bx)
                $fatal(1,"incorrect request or stream pause");
            serial=serial+1;
        end
    endtask
    task streak;
        input integer l;
        input integer r;
        input request;
        begin
            for(i=0;i<6;i=i+1) frame(l,r,196608,request && i==5);
        end
    endtask
    task handoff;
        input [9:0] g;
        input [19:0] e;
        begin
            if(dut.new_e!==e || dut.new_g!==g)$fatal(1,"meter target");
            @(negedge clk);#1;
            if(dut.u_init.st!==dut.u_init.S_SYNC_LOAD || dut.u_init.phase!==4 ||
               dut.u_init.cur_bus!==1 || dut.ae_locked!==0 || dut.flip_hw_ok!==0 ||
               dut.gain_q4!==g || dut.exp_q4!==e || dut.engine.allow!==0 ||
               dut.engine.meter_permit!==0 || dut.adjust!==0 || dut.pause!==0 ||
               dut.engine.meter.count!==1 || dut.engine.meter.settle!==20)
                $fatal(1,"handoff, quiet period or admission");
        end
    endtask
    initial begin
        force dut.locked=1;
        force dut.pix=0;force dut.tx=0;
        force dut.vts_req=correction;force dut.vts_value=16'd984;force dut.vts_eye=0;
        force dut.vts_locked=1;force dut.vts_fault=0;
        force dut.pair_dt_cyc=0;force dut.pair_dline=0;
        force dut.line_valid=1;force dut.line_left=1306;force dut.line_right=1306;
        force dut.engine.launch=0;force dut.engine.cancel=cancel_frame;
        force dut.engine.fire=0;force dut.engine.commit=finish_frame;
        start(32,4096);streak(100,100,0);
        start(32,4096);streak(40,40,1);handoff(32,6144);
        start(200,15680);streak(40,40,1);handoff(248,15680);
        start(248,15680);streak(60,59,0);
        start(248,15680);streak(59,60,0);
        start(248,15680);streak(59,59,1);handoff(372,15680);
        start(372,15680);streak(10,10,0);
        start(372,15680);streak(170,170,1);handoff(248,15680);
        start(248,15680);streak(170,170,1);handoff(186,15680);
        $display("PASS METER 9 54 5");
        start(248,15680);
        for(i=0;i<5;i=i+1)frame(20,20,196608,0);
        frame(20,20,196607,0);
        if(dut.engine.meter.under!==0)$fatal(1,"partial raster kept streak");
        for(i=0;i<5;i=i+1)frame(20,20,196608,0);
        cancel_frame=1;frame(20,20,196608,0);cancel_frame=0;
        if(dut.engine.meter.under!==0)$fatal(1,"cancel retained streak");
        start(248,15680);streak(20,20,1);correction=1;#1;
        if(dut.adjust!==0 || dut.engine.meter_permit!==0)$fatal(1,"pending VTS not prioritised");
        @(negedge clk);#1;
        if(dut.u_init.phase!==8 || dut.gain_q4!==248 || dut.engine.meter.count!==0 ||
           dut.u_init.vts_latched!==984 || dut.u_init.st!==dut.u_init.S_SYNC_LOAD)
            $fatal(1,"lost VTS priority");
        start(248,15680);streak(20,20,1);dut.u_init.err_flags=8;#1;
        if(dut.engine.allow!==0 || dut.adjust!==0)$fatal(1,"fault request accepted");
        @(negedge clk);#1;
        if(dut.gain_q4!==248 || dut.u_init.st!==dut.u_init.S_DONE)$fatal(1,"fault handoff");
        dut.u_init.startup_fault=1;#1;
        if(ca!==0 || cb!==0)$fatal(1,"sensor release on boot fault");
        start(248,15680);streak(20,20,1);handoff(372,15680);
        if(serial!=84)$fatal(1,"wrong number of shortened meter cases");
        $display("PASS PRIORITY PARTIAL CANCEL VTS FAULT RESET");
        $display("PASS HANDOFF %0d %0d",serial,cycles);
        $finish;
    end
endmodule
"""


def input_files(project, manifest):
    return {k: design.pinned(project/"src"/k, h) for k,h in manifest["hdl"].items()}


def verify(project, seal=False):
    root = design.folder(project, "logic")
    record = design.verify(project)
    files = input_files(project, record)
    check(design.tool_check(project) == record["toolchain"], "simulation tool drift")
    result = dict(run=project.name, source=sha(raw(project/"assembly.json")), tools=record["toolchain"],
                  synthetic=True, hardware=False, accelerated=True, aperture=[4096,32],
                  new_full_exposures=0, formal={})
    for negative, name in enumerate(("fixed", "old_ceiling")):
        path = root/name
        check(raw(path/"miter.v") == equivalent(files, bool(negative)) and raw(path/"prove.ys") == FORMAL
              and raw(path/"exit.txt") == str(negative).encode("ascii"), "changed equivalence run")
        report = formal_report(raw(path/"proof.log"), negative, bool(negative))
        result["formal"][name] = dict(report, miter=sha(raw(path/"miter.v")), script=sha(FORMAL))
    events = raw(root/"board.log")
    check(raw(root/"board.sv") == BOARD and raw(root/"compile.log") == b"" and
          raw(root/"exit.txt") == b"0" and re.fullmatch(
              rb"PASS METER 9 54 5\nPASS PRIORITY PARTIAL CANCEL VTS FAULT RESET\n"
              rb"PASS HANDOFF 84 196\nboard.sv:\d+: \$finish called at 1961 \(1s\)\n",
              events.replace(b"\r\n",b"\n")), "bad top-level handoff witness")
    result["top"] = dict(test=sha(BOARD), binary=sha(raw(root/"board.vvp")), log=sha(events),
                         states=84, clock_edges=196, exposure_handovers=6, vts_preemptions=1)
    with TemporaryDirectory(dir=root) as temp:
        result["elaboration"] = elaborate(project/"src", Path(temp))
    check(result["elaboration"] == design.reference()["elab"], "incomplete board hierarchy")
    target = root/"logic.json"
    body = design.dump(result)
    if seal:
        create(target, body)
    check(raw(target) == body, "changed logic evidence")
    return sha(body)


def run(project):
    manifest = design.verify(project)
    check(manifest["toolchain"] == design.tool_check(project), "toolchain changed")
    files = input_files(project, manifest)
    root = design.folder(project, "logic")
    root.mkdir()
    for negative, name in enumerate(("fixed", "old_ceiling")):
        wd = root/name
        wd.mkdir()
        print(name, formal(files, bool(negative), wd), flush=True)
    create(root/"board.sv", BOARD)
    code, data = execute(board_command(project/"src", False), root)
    create(root/"compile.log", data)
    check(code == 0 and not data.strip(), "handoff compilation diagnostic")
    code, data = execute([design.OSS/"bin/vvp.exe", "board.vvp"], root)
    create(root/"board.log", data)
    create(root/"exit.txt", str(code).encode("ascii"))
    check(code == 0 and manifest == design.verify(project), "board handoff or source mismatch")
    return verify(project, seal=True)


if __name__ == "__main__":
    from track_limits import restrict
    restrict()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("--simulate", action="store_true")
    args = parser.parse_args()
    print((run if args.simulate else verify)(design.run_path(args.run)))
