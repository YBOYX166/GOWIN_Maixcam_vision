"""Guard42 panel, management and DDR output checks with the OSR3 GMII source."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

import board19_gate as original
import board19_io as base
import board19_osr3_stage as design
from board19_pins import change, check, create, raw, sha


def benches(top, wrapper):
    # Feed a legal synchronous dual-pixel word through the actual staged MAC.
    # The quiet test has no need for raw sensor or recorded network inputs.
    _, params = design.binding(wrapper)
    link = raw(base.LINK)
    start = link.index(b"    reg [55:0] datum;")
    end = link.index(b"    integer wanted=", start)
    link = link[:start] + b"""    reg [71:0] datum;
    wire bad_mac;
    always @(posedge tx)begin
        datum<={20'h04002,rd,8'd11,20'h04002,rd,8'd59};
        if(!trst && bad_mac)$fatal(1,"MAC fault");
    end
    osr3_mac_v19 #(.W(640),.H(480),.EPOCH(99),.CAL_ID(32'd1),.CALIBRATED(1),""" + params + b""") mac(
        tx,trst,start,512'd0,{32'd5,tag,16'd0,32'd0},
        busy,done,rd,datum,tx_en,octet,bad_mac);
""" + link[end:]
    for old, new, n in ((b"1494", b"1478", 3), (b"1598", b"1065", 1), (b"1599", b"1066", 2),
                        (b"PASS real OSC9", b"PASS real OSR3", 1)):
        link = change(link, old, new, n)
    integrated = base.link.make(link.decode("ascii"), top.decode("ascii"))
    unit = change(raw(base.TEST), b"1494", b"1478", 7)
    unit = change(unit, b"1599", b"1066", 6)
    unit = change(unit, b"input bad;", b"input integer bad;")
    unit = change(unit, b"52:d=8'h43;53:d=bad ? 0 : 8'h39;",
                  b"52:d=8'h52;53:d=bad==1 ? 0 : 8'h33;")
    unit = change(unit, b"60:d=8'h06;61:d=8'h40;",
                  b"60:d=8'h04;61:d=bad==2 ? 8'h2a:8'h2b;")
    unit = change(unit, b"78:d=(tag==1066) ? 8'h0f:8'h0e;", b"""78:d=(tag==1066 && bad!=3) ? 8'h0f:8'h0e;
                    79:d=bad==4 ? 8'd5:8'd6;
                    80:d=bad==5 ? 8'd5:8'd9;
                    81:d=bad==6 ? 8'd4:8'd5;""")
    unit = change(unit, b"packet(1066,1478,-1,1);",
                  b"\n        ".join(f"packet(1066,1478,-1,{k});".encode() for k in range(1, 7))
                  + b"\n        packet(1066,1477,-1,0);\n        packet(1066,1479,-1,0);")
    unit = change(unit, b"PASS OSC9", b"PASS OSR3")
    basic = base.guard.stimulus(unit.decode("ascii"), raw(base.PROBE).decode("ascii"))
    return {job: integrated if job in ("legacy", "hdmi_guard_link", "hdmi_guard_shared_reset")
            else basic for job in base.JOBS}


def inputs(project):
    design.verify(project)
    src = project / "src"
    top = src / "contest_board_v9.v"
    tests = benches(raw(top), raw(design.PARENT / "src" / design.CORE))
    rtl = [src / key for key in (design.BRIDGE, "ms7210_rom_v8.v", "xyz8_v12.v",
                                  design.PACK, design.XYZ, design.MAC, "latency_uart_v9.v", "uart_tx_8n2.v")]
    bridge = design.PARENT / "src" / design.BRIDGE
    files = [Path(__file__), Path(base.__file__), Path(base.guard.__file__), Path(base.link.__file__),
             Path(base.link.port.__file__), base.PROBE, base.LINK, base.TEST, base.link.MODEL, top,
             project / "assembly.json", *rtl]
    check(len(set(p.name for p in files)) == len(files), "aliased I/O sources")
    meta = dict(run=project.name, inputs={p.name: sha(raw(p)) for p in files},
                tests={job: sha(body) for job, body in tests.items()}, legacy=sha(raw(bridge)),
                physical=False, external_pass=None)
    return tests, rtl, bridge, meta


def elaborate(project):
    stubs = base.profile.PARENT / "stubs.v"
    design.pinned(stubs, original.STUBS)
    src = project / "src"
    units = sorted(src.glob("*.v"))
    check(len(units) == 61, "full design module list")
    oss = base.link.OSS
    env = dict(os.environ, PATH=os.pathsep.join([str(oss / "bin"), str(oss / "lib"), os.environ["PATH"]]))
    cmd = [oss / "bin/iverilog.exe", "-g2012", "-tnull", "-I", src, "-s", original.TOP, stubs, *units]
    with tempfile.TemporaryDirectory(dir=design.folder(project, "io")) as work:
        proc = subprocess.run(cmd, cwd=work, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              timeout=180, creationflags=subprocess.CREATE_NO_WINDOW)
    check(not proc.returncode and not proc.stdout.strip(), "full-board elaboration or diagnostic")
    return dict(rtl=len(units), stubs=original.STUBS, diagnostics=sha(proc.stdout))


def run(project):
    tests, rtl, legacy, before = inputs(project)
    root = design.folder(project, "io")
    root.mkdir()
    oss = base.link.OSS
    env = dict(os.environ, PATH=os.pathsep.join([str(oss / "bin"), str(oss / "lib"), os.environ["PATH"]]))
    for job in base.JOBS:
        negative = job == "legacy"
        sources = [legacy if negative and p.name == design.BRIDGE else p for p in rtl]
        top = "hdmi_guard_link" if negative else job
        with tempfile.TemporaryDirectory(dir=root) as work:
            create(Path(work) / "test.sv", tests[job])
            cmd = [oss / "bin/iverilog.exe", "-g2012", "-s", "GRS_INST", "-s", top, "-o", "trial.vvp",
                   base.link.MODEL, *sources, "test.sv"]
            result = subprocess.run(cmd, cwd=work, env=env, capture_output=True, timeout=120,
                                    creationflags=subprocess.CREATE_NO_WINDOW)
            check(not result.returncode and not re.search(rb"error|expects|unknown|pruning|padding",
                                                          result.stderr, re.I), "pin compile failed: " + job)
            sim = subprocess.run([oss / "bin/vvp.exe", "trial.vvp"], cwd=work, env=env,
                                 capture_output=True, timeout=1800, creationflags=subprocess.CREATE_NO_WINDOW
                                 | subprocess.BELOW_NORMAL_PRIORITY_CLASS)
            log = sim.stdout + sim.stderr
            create(root / (job + ".log"), log)
            check(bool(sim.returncode) == negative, "unexpected return code: " + job)
            base.validate(job, log.decode("utf8").replace("\r\n", "\n"))
        print("checked", job, flush=True)
    check(inputs(project)[3] == before, "I/O source drift during run")
    return verify(project, seal=True)


def verify(project, seal=False):
    root = design.folder(project, "io")
    record = inputs(project)[3]
    record["checks"] = {}
    for job in base.JOBS:
        body = raw(root / (job + ".log"))
        text = body.decode("utf8").replace("\r\n", "\n")
        result = base.validate(job, text)
        if job == "hdmi_guard_wire_test":
            check("PASS OSR3" in text and "14 segments" in text, "missing malformed-tail controls")
        record["checks"][job] = dict(log=sha(body), result=result)
    record["elaboration"] = elaborate(project)
    data = design.dump(record)
    path = root / "receipt.json"
    if seal:
        create(path, data)
    check(raw(path) == data, "stale panel, UART or DDR output test")
    return sha(data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run")
    p.add_argument("--simulate", action="store_true")
    a = p.parse_args()
    print((run if a.simulate else verify)(design.run_path(a.run)))
