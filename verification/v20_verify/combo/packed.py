"""Optional recorder specialization only. Never edit the locked packet core."""
from __future__ import annotations

from argparse import ArgumentParser
import json
import re
import subprocess
from stage import digest,check,put
from verify import BOARD,HERE,OUT,SRC,SOURCES,run,OSS,IVL,GCC,INC

HISTORY="osh4_history_v20.v"
BANK="osh4_record_bank_v20.v"
BASE="798437c160723ce49afb257608c66b4c31ac13ad6e07d431bb162650f341ef40"


def generate(original):
    text=original.replace(b"\r\n",b"\n")
    check(digest(text)==BASE,"locked recorder changed; review timing and handshakes before reuse")
    code=text.decode("ascii")

    def replace_once(old,new):
        nonlocal code
        check(code.count(old)==1,"recorder marker")
        code=code.replace(old,new)

    replace_once("output reg [255:0] axi_wdata","output wire [255:0] axi_wdata")
    replace_once("output reg [31:0] m_commit_ticks","output wire [31:0] m_commit_ticks")
    left=code.index("    reg [256:0] headers")
    right=code.index("    assign busy=",left)
    code=code[:left]+"""    wire [256:0] header;
    reg [8:0] wp,rp;
    wire [8:0] depth=wp-rp;
    wire full=depth==9'd256;
    // The exported six-bit peak diagnostic saturates. Full detection
    // always uses the complete nine-bit occupancy above.
    wire [5:0] observed_depth=|depth[8:6] ? 6'd63 : depth[5:0];
"""+code[right:]
    left=code.index("    always @(posedge clk)begin\n        if(push && !full)fifo")
    right=code.index("    always @(posedge clk)begin\n        if(rst)begin",left)
    code=code[:left]+"""    osh4_record_bank_v20 packed_storage(
        .clk(clk),.rst(rst),.push(push && !full),.pop(pop),
        .write_slot(wp[7:0]),.read_slot(rp[7:0]),
        .in_beat({~next_crc,incoming,pack}),.out_beat(axi_wdata),
        .frame(slot),.first(first),.last(state==DRAIN && s_commit),.load(state==LOAD),
        .fields({s_frame_id,s_timestamp,s_calib_id,s_cfg_epoch,
                 s_session_id,s_dt_cyc,s_line_l,s_line_r,s_swap}),
        .age(s_commit_ticks),.header(header),.ticks(m_commit_ticks));
"""+code[right:]
    replace_once("if(depth>peak_writes)peak_writes<=depth;",
                 "if(observed_depth>peak_writes)peak_writes<=observed_depth;")
    return code.encode("ascii")


def specialize(parts):
    check(HISTORY in parts and BANK not in parts,"recorder specialization order")
    return {**parts,HISTORY:generate(parts[HISTORY]),BANK:(BOARD/BANK).read_bytes()}


def fingerprints():
    src={HISTORY:(SRC/HISTORY).read_bytes(),SOURCES[0].name:SOURCES[0].read_bytes()}
    return {k:digest(b.replace(b"\r\n",b"\n")) for k,b in
            {**specialize(src),"original.v":src[HISTORY],
             "packed.cpp":(HERE/"packed.cpp").read_bytes()}.items()}


def proven(name):
    check(type(name) is str and re.fullmatch(r"[a-z][a-z0-9_]{1,25}",name),"proof name")
    root=OUT/name
    p=root/"result.json"
    check(p.resolve()==p and p.stat().st_size<32768,"proof path")
    result=json.loads(p.read_bytes())
    check(result["source_hashes"]==fingerprints() and result["physical"] is False,"record bank changed")
    for field,count in (("baseline",32),("packed",256)):
        log=root/str(count)/"run.log"
        check(log.resolve()==log,"log alias")
        lines=log.read_text(encoding="ascii").splitlines()
        check(lines[0]==f"PASS depth={count} latest grant={4*count+4} first overflow={4*count+5}"
              and lines[1:]==result[field],"test evidence mismatch")
    check(len(result["baseline"])==3 and len(result["packed"])==4 and
          result["baseline"]==result["packed"][:3] and "hold=900" in result["packed"][3]
          and "fault=0" in result["packed"][3],"incomplete packed trial")
    return {"name":name,"proof_sha256":digest(p.read_bytes()),"write_depth":256}


def shape(target,top,count,sources):
    hdl=" ".join(sources)
    flow=(f"read_verilog -sv {hdl}; chparam -set ENABLE 1 -set ALLOW_RAW_ONLY 1 {top}; "
          f"hierarchy -check -top {top}; proc; opt; check -assert; memory_dff; "
          "memory_collect; opt_clean; check -assert; "
          f"write_json {(target/'shape.json').as_posix()}")
    run([OSS/"bin/yosys.exe","-q","-l",target/"shape.log","-p",flow],IVL)
    design=json.loads((target/"shape.json").read_bytes())
    banks=[]
    for module in design["modules"].values():
        for key,cell in module["cells"].items():
            if cell["type"]=="$mem_v2":
                params=cell["parameters"]
                values=tuple(int(params[x],2) for x in ("SIZE","WIDTH","RD_PORTS","WR_PORTS",
                                                        "RD_CLK_ENABLE","WR_CLK_ENABLE"))
                banks.append(values)
    print("inferred storage (depth,width,ports,clocks)",banks,flush=True)
    if count==256:
        check(banks==[(512,128,1,1,1,1)],"new storage shape")
    else:
        check((32,256,1,1,1,1) in banks,"original storage shape")


def trial(directory,count,lint_only=False):
    target=directory/str(count)
    target.mkdir()
    src={HISTORY:(SRC/HISTORY).read_bytes(),SOURCES[0].name:SOURCES[0].read_bytes()}
    if count==256:
        src=specialize(src)
    for name,source in src.items():
        put(target/name,source)
    put(target/"packed.cpp",(HERE/"packed.cpp").read_bytes())
    sources=[(target/k).as_posix() for k in src]
    options=dict(creationflags=subprocess.CREATE_NO_WINDOW|subprocess.BELOW_NORMAL_PRIORITY_CLASS)
    top="osh4_history_v20"
    obj=target/"obj"
    shape(target,top,count,sources)
    run([OSS/"bin/iverilog.exe","-g2012","-Wall","-tnull","-s",top,*sources],IVL,**options)
    run([OSS/"bin/verilator_bin.exe","--cc","--Mdir",obj.as_posix(),"--top-module",top,
         "-Wall","-Wno-UNUSEDSIGNAL","-GENABLE=1'b1","-GALLOW_RAW_ONLY=1'b1",*sources],**options)
    if lint_only:
        return
    exe=target/"test.exe"
    with (target/"compile.log").open("xb") as stream:
        run([GCC/"g++.exe","-std=c++17","-Wno-attributes","-O2",
             "-I"+obj.as_posix(),"-I"+INC.as_posix(),"-I"+(INC/"vltstd").as_posix(),
             INC/"verilated.cpp",INC/"verilated_threads.cpp",*sorted(obj.glob("*.cpp")),
             target/"packed.cpp","-o",exe,"-lpsapi"],limit=420,stdout=stream,
             stderr=subprocess.STDOUT,**options)
    log=target/"run.log"
    with log.open("xb") as stream:
        run([exe,str(count)],stdout=stream,limit=420,**options)
    text=log.read_text(encoding="ascii")
    print(text,flush=True)
    return text.splitlines()[1:]


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("--lint",action="store_true")
    opts=p.parse_args()
    check(re.fullmatch(r"[a-z][a-z0-9_]{1,25}",opts.name),"run name")
    home=OUT/opts.name
    check(home.resolve()==home,"output path")
    home.mkdir(parents=True)
    a,b=(trial(home,count,opts.lint) for count in (32,256))
    if opts.lint:
        print("PASS both histories elaborate, RAM shape and lint only")
        raise SystemExit(0)
    check(len(a)==3 and len(b)==4 and a==b[:3],"different replay, CRC or cycle count")
    check("hold=900" in b[-1] and "peak=63" in b[-1] and "fault=0" in b[-1],
          "extended stall test")
    result=dict(baseline=a,packed=b,physical=False,source_hashes=fingerprints())
    put(home/"result.json",(json.dumps(result,indent=2)+"\n").encode())
    proven(opts.name)
    print("PASS same RAW and Q6, same cycles, injected CRC rejected and long stalls absorbed")
