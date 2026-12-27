"""Specialize only the unconnected management bus in a private HD build."""
from __future__ import annotations

import re


def camera_buses(body: bytes) -> bytes:
    # Board camera pins are buses 1 and 2. Bus zero would belong to a
    # different board function, and is not routed on this acquisition top.
    # Never reduce a floating tri-state into an internal logic signal.
    for name in (b"scl",b"sda"):
        pad = b"    assign "+name+b"[0] = (bus_r == 2'd0 && "+name+b"_h == 1'b0) ? 1'b0 : 1'bz;"
        sense = b"    wire "+name+b"_raw = "+name+b"[bus_r];"
        if body.count(pad)!=1 or body.count(sense)!=1:
            raise ValueError("SCCB source changed")
        body=body.replace(pad,b"    // The HD acquisition board connects only camera buses 1 and 2.")
        body=body.replace(sense,b"    wire "+name+b"_raw = bus_r == 2'd1 ? "+name+
                          b"[1] : bus_r == 2'd2 ? "+name+b"[2] : 1'b1;")
    if re.search(rb"\b(?:scl|sda)\[(?:0|bus_r)\]",body):
        raise ValueError("unexpected third bus reference")
    return body


def timeout_width(body: bytes) -> bytes:
    # The counter saturates at COMMAND_LIMIT. Include the endpoint rather
    # than relying on PDS to truncate an inferred 32-bit accumulator.
    old=b"    reg [31:0] age,command_age,prev_a,prev_b;"
    if (body.count(old)!=1 or body.count(b"command_age<COMMAND_LIMIT")!=1 or
            body.count(b"command_age>=COMMAND_LIMIT")!=1):
        raise ValueError("camera command timer changed")
    return body.replace(old,b"    reg [31:0] age,prev_a,prev_b;\n"
                            b"    reg [$clog2(COMMAND_LIMIT+1)-1:0] command_age;")


if __name__=="__main__":
    from stage import sensor_sources
    from verify import HERE,OUT,OSS,IVL,check,run
    OUT.mkdir(exist_ok=True,parents=True)
    check(OUT.resolve()==OUT,"output alias")
    source=sensor_sources()["i2c_master.v"]
    original=source.replace(b"module i2c_master #",b"module i2c_before #")
    check(source!=original,"unmatched module")
    (OUT/"dual_sccb.v").write_bytes(original+b"\n"+camera_buses(source))
    exe=OUT/"dual_sccb.vvp"
    run([OSS/"bin/iverilog.exe","-g2012","-s","tb_dual_sccb","-o",exe,
         OUT/"dual_sccb.v",HERE/"tb_dual_sccb.sv"],IVL)
    run([OSS/"bin/vvp.exe",exe],IVL)
    from stage import panel_sources
    for mode in range(4):
        phase=panel_sources(dual_only=True,y8=mode==3)["hd_phase_v20.v"]
        bench=(HERE.parent/"core/tb_hd_phase_v20.sv").read_bytes()
        if mode==3:
            if bench.count(b"CLK10=MODE==0 ? 864:944")!=1:
                raise ValueError("test clock marker")
            bench=bench.replace(b"CLK10=MODE==0 ? 864:944",b"CLK10=1184")
        (OUT/"dual_phase.sv").write_bytes(phase+b"\n"+bench)
        run([OSS/"bin/iverilog.exe","-g2012","-s","tb_hd_phase_v20",
             f"-Ptb_hd_phase_v20.MODE={mode}","-o",exe,OUT/"dual_phase.sv"],IVL)
        run([OSS/"bin/vvp.exe",exe],IVL)
