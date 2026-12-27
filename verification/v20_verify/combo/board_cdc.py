"""Inspect actual post-synthesis stage chains on a RAW digital board.

PG2L200H does not recognize ASYNC_REG. Verify the implemented DFF topology,
the early-stage fanout and all four physical SCCB pads. This is a structural
check only. It cannot establish a metastability rating, skew or board timing.
"""
from argparse import ArgumentParser
import json
import re

from route import select
from stage import check, digest, TOP, put
from cdc import Check


def core(vm):
    text=vm.decode("utf8",errors="replace")
    names=r"hd_\w+|osh4_\w+|pair_timestamp_v6(?:_\d+)?|i2c_master"
    return dict(re.findall(r"^module ("+names+r")\b(.*?)^endmodule",text,re.M|re.S))


def pads(top):
    got={}
    for cell in re.findall(r"GTP_IOBUF[^;]+;",top):
        pairs=dict(re.findall(r"\.(IO|O|I|T)\s*\(([^)]+)\)",cell))
        name=pairs.get("IO","")
        if not name.startswith("i2c_"):
            continue
        check(name not in got and pairs["I"]=="1'b0" and
              "_tri_enable" in pairs["T"] and pairs["O"] and
              (name.startswith("i2c_scl") or top.count("("+pairs["O"]+")")>=2),
              "SCCB pad "+name)
        got[name]=pairs
    check(set(got)=={f"i2c_s{w}[{i}]" for w in ("cl","da") for i in (1,2)}
          and len({v["T"] for v in got.values()})==4 and
          len({v["O"] for v in got.values()})==4,"four open-drain pad drivers")
    return sorted(got)


def audit(name,lab=False):
    dest,record=select(name,lab)
    vm=dest/"prj_tasks/syn_1/synthesize"/(TOP+"_syn.vm")
    check(vm.resolve()==vm,"indirect netlist")
    body=vm.read_bytes()
    modules=core(body)
    stats=dict(net_sha256=digest(body),profile=record["profile"],
               physical_signoff=False,mtbf=None,skew_ps=None)
    check(record["profile"]==("lab_timing_only" if lab else "raw"),"wrong board profile")
    stats["open_drain"]=pads(modules[TOP])
    resets=stores=formats=timers=0
    for n,b in modules.items():
        if not n.startswith(("hd_dvp_rows_","osh4_reset_","pair_timestamp_","hd_sensor_format_")):
            continue
        c=Check(b)
        if n.startswith("hd_dvp_rows_"):
            clk=c.cells["vs_toggle_vname"][1]["CLK"]
            check(clk in ("nt_cam1_pclk","nt_cam2_pclk"),"wrong camera clock")
            c.chain("release_clock","1'b0",clk,"arst","P")
            c.gray(4,(clk,"release_clock[2]"),("clk","arst"))
            stores+=1
        if n.startswith("hd_sensor_format_"):
            clk=c.cells["toggle_vname"][1]["CLK"]
            c.chain("release_pipe","1'b0",clk,"arst","P")
            formats+=1
        if n.startswith("osh4_reset_"):
            clk=c.cells["sync[0]"][1]["CLK"]
            c.chain("sync","1'b0",clk,"arst","P")
            check(c.cells["sync[3]"]==("_P",dict(D="sync[2]",Q="rst",CLK=clk,P="arst")),
                  "incomplete reset release")
            resets+=1
        if n.startswith("pair_timestamp_"):
            p=c.cells["hs1[0]"][1]
            for i in (1,2):
                c.chain(f"hs{i}",f"nt_cam{i}_href",p["CLK"],p["R"])
                c.chain(f"s{i}_sync",f"cam{i}_vs_tog_async",p["CLK"],p["R"])
            timers+=1
    check((stores,formats,resets,timers)==(2,2,4,2),"missing synchronizers")

    pic=Check(modules["osh4_pipeline_v20"])
    pic.chain("link_ok","nt_led[1]","clk","rst")
    phase=pic.cells["phase_ok[0]"][1]["D"]
    if lab:
        check(phase not in ("1'b0","1'b1"),"inactive sensor and ROM readiness")
    else:
        check(phase=="\\sensors/locked ","inactive sensor readiness")
    pic.chain("phase_ok",phase,"clk","rst")
    uart=Check(modules["osh4_control_v20"])
    uart.chain("levels","nt_uart_rx","clk","rst","S")
    scc=Check(modules["i2c_master"])
    scc.dff("sda_sync[0]","sda_raw","nt_clk","rst","S",True)
    scc.dff("sda_sync[1]","sda_sync[0]","nt_clk","rst","S")
    for i in (1,2):
        Check(modules["hd_init_v20"]).chain(f"vs{i}",f"nt_cam{i}_vsync","nt_clk","rst")
    sensor=Check(modules["hd_sensor_v20"])
    for i,src in enumerate(["good_b","good_a"]):
        rst=sensor.cells[f"a1[{i}]"][1]["R"]
        sensor.dff(f"a1[{i}]",src,"nt_clk",rst,first=True)
        sensor.dff(f"a2[{i}]",f"a1[{i}]","nt_clk",rst)
    slots=[]
    for n,b in modules.items():
        if not n.startswith("osh4_stream_v20"):
            continue
        mac=Check(b)
        count=sum(k.startswith("ws1[") for k in mac.cells)
        slots.append(count)
        mac.gray(count,("clk","rst"),("tx","trst"))
        mac.chain("cable","nt_led[1]","tx","trst")
    check(sorted(slots)==([3,5] if lab else [3]),"queue widths")
    tx=Check(modules["osh4_transport_v20"])
    tx.chain("hold","1'b0","tx","clear_tx","P")
    tx.dff("hold[3]","hold[2]","tx","clear_tx","P")
    pipes=[(0,"tx_error[0]"),(2,"sent")]
    if lab:
        pipes.append((1,"tx_error[1]"))
    for bit,src in pipes:
        tx.dff(f"status1[{bit}]",src,"clk","rst",first=True)
        tx.dff(f"status2[{bit}]",f"status1[{bit}]","clk","rst")
    ddr=Check(modules["osh4_ddr_bridge_v20"])
    for src,launch,recv in (("w",("clk","rst"),("dclk","drst")),("r",("dclk","drst"),("clk","rst"))):
        for i in range(4):
            origin=f"{src}gray[{i}]"
            kind,p=ddr.cells[origin]
            check(kind in ("_R","_RE") and p["Q"]==origin and
                  (p["CLK"],p["R"])==launch and p["D"] not in ("1'b0","1'b1"),
                  "DDR Gray source "+origin)
            first=f"{src}1[{i}]"
            ddr.dff(first,origin,*recv,first=True)
            ddr.dff(f"{src}2[{i}]",first,*recv)
    for i in range(6):
        ddr.dff(f"err1[{i}]",f"d_fault[{i}]","clk","rst",first=True)
        check(ddr.cells[f"err2[{i}]"]==("_R",dict(Q=f"errors[{i+6}]",
                CLK="clk",D=f"err1[{i}]",R="rst")),"fault pipe")
    for i,src in ((1,"running"),(2,"ok1")):
        check(ddr.cells[f"ok{i}_vname"]==("_R",dict(Q=f"ok{i}",CLK="clk",D=src,R="rst")),
              "ready synchronizer")
    check(len(re.findall(r"\.\w+\s*\(ok1\)",modules["osh4_ddr_bridge_v20"]))==2,"early DDR ready use")
    stats.update(gray_sources=30,gray_sync=60,reset_release=32,
                 pair_timestamps=24,uart=3,sccb=2,sensor_vsync=6,
                 sensor_format=4,phase=3,link=6,tx_status=4,ddr_status=14)
    if lab:
        stats.update(gray_sources=40,gray_sync=80,link=9,tx_status=6)
    return stats


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("--lab",action="store_true",help="timing-only synthetic depth")
    p.add_argument("--save",action="store_true")
    args=p.parse_args()
    status=audit(args.name,args.lab)
    print("PASS",status)
    if args.save:
        dest=select(args.name,args.lab)[0]/"cdc.json"
        encoded=(json.dumps(status,indent=2)+"\n").encode("utf8")
        if dest.exists():
            check(dest.read_bytes()==encoded,"CDC drift")
        else:
            put(dest,encoded)
