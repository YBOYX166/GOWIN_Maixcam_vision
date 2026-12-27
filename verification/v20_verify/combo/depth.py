"""Full digital HD: grid boot, DVP, depth, recorder, DDR host port, UART and MAC.

This is an independent synthetic test. There are no camera or network APIs.
The executable uses a boundary model instead of the encrypted controller.
"""
from __future__ import annotations

from argparse import ArgumentParser
from hashlib import sha256
import json
import re
from pathlib import Path
import subprocess
import sys
from zlib import crc32

import numpy as np

from command import request,reply
from verify import HERE,OUT,BOARD,SOURCES,PIPELINE,ENV,OSS,IVL,GCC,INC,check
import grid
from stage import put,digest
import chain

MODEL="combo_depth"
DRIVER="depth.cpp"
REFERENCE=OUT.parent/"core/tail_test/wire.bin"


def wrapper(module):
    # Reuse the declared bus verbatim. Only the LUT ports now terminate in
    # the real ROM loader rather than an external digital stimulus.
    ports=module.decode("ascii").split("\n)(",1)[1].split("\n);",1)[0]
    ports=ports.replace(",link,sensor_ok,",",link,")
    ports=ports.replace("input wire lut_v,lut_sop,lut_eop,input wire [7:0] lut_byte,","")
    for name in ("grid_sealed","[31:0] grid_crc","[14:0] grid_bytes","[4:0] grid_acks"):
        ports=ports.replace("input wire "+name,"output wire "+name)
    check("sensor_ok" not in ports and "lut_v" not in ports and "output wire grid_sealed" in ports,
          "pipeline port change")
    return f"""module {MODEL}({ports}
);
    wire [14:0] cursor;
    wire [7:0] data,lut_byte;
    wire lut_v,lut_sop,lut_eop;
    osh4_grid_rom_v20 rom(.clk(clk),.address(cursor),.data(data));
    osh4_grid_boot_v20 #(.EXPECT_CRC(32'h3fdd0e2f)) boot(
        .clk(clk),.rst(rst),.ack(lut_ack),.installed(installed),.grid_error(grid_error),
        .address(cursor),.data(data),.valid(lut_v),.sop(lut_sop),.eop(lut_eop),
        .payload(lut_byte),.ready(grid_sealed),.failed(grid_fault),
        .measured_crc(grid_crc),.node_bytes(grid_bytes),.acked_chunks(grid_acks));
    osh4_pipeline_v20 #(
        .ENABLE(1'b1),.RAW_ONLY(1'b0),.ENABLE_HISTORY(1'b1),.MODE(8'd2),
        .BUILD_ID(32'h7f200021),.GRID_ID(32'h7f200021),.GRID_CRC(32'h3fdd0e2f),.EPOCH(16'd1),
        .FX_INT(1172),.FY_INT(1172),.CX_INT(640),.CY_INT(360),.FB_MM_Q6(2250240),
        .SRC_IP(32'hc0000201),.DST_IP(32'hc0000202),
        .SRC_MAC(48'h020000000001),.DST_MAC(48'h020000000002)
    ) stream(.sensor_ok(grid_sealed),.*);
endmodule
""".encode("ascii")


def files():
    parts=chain.files("fast32")
    parts.pop(chain.DUT+".v")
    for p in (*SOURCES,*PIPELINE,BOARD/"osh4_grid_boot_v20.v"):
        check(p.name not in parts or parts[p.name]==p.read_bytes(),"source mismatch")
        parts[p.name]=p.read_bytes()
    parts["osh4_grid_rom_v20.v"]=grid.source(Path("nodes.mem"))
    parts[MODEL+".sv"]=wrapper(parts["osh4_pipeline_v20.v"])
    return parts


def execute(cmd, cwd, log, env=ENV):
    with log.open("xb") as f:
        p=subprocess.run(cmd,cwd=cwd,env=env,timeout=5400,
                         creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS|subprocess.CREATE_NO_WINDOW,
                         stdout=f,stderr=subprocess.STDOUT)
    if p.returncode:
        print(log.read_text(errors="replace")[-1200:])
    check(p.returncode==0, "command failed, see "+log.name)


def build(d, lint_only=False):
    src=d/"src";obj=d/"obj"
    src.mkdir(parents=True)
    parts=files()
    for name,data in parts.items():
        put(src/name,data)
    put(d/"sources.json",json.dumps({k:digest(v) for k,v in parts.items()},indent=2).encode())
    execute([OSS/"bin/iverilog.exe","-g2012","-s",MODEL,"-tnull",*sorted(parts)],src,d/"iv.log",IVL)
    if lint_only:
        print("PASS synthetic integrated metric top elaboration")
        return
    # Use the same conservative one-compiler-at-a-time strategy as the
    # independent digital depth test. Legacy warning switches apply only to
    # this fixture, not the standalone -Wall acquisition and DMA regression.
    obj.mkdir()
    flags=["-Wno-"+key for key in "WIDTH CASEINCOMPLETE UNSIGNED CMPCONST UNUSED "
           "UNOPTFLAT DECLFILENAME BLKSEQ LATCH PINMISSING".split()]
    execute([OSS/"bin/verilator_bin.exe","--cc","--Mdir",obj.as_posix(),"--top-module",MODEL,
             *flags,*sorted(parts)],src,d/"verilate.log")
    bodies=[INC/"verilated.cpp",INC/"verilated_threads.cpp",*sorted(obj.glob("*.cpp"))]
    check(len(bodies)>3,"empty Verilator model")
    put(obj/"compile.rsp","".join(f'"{p.as_posix()}"\n' for p in bodies).encode())
    execute([*compiler(obj),"-c","@compile.rsp"],obj,d/"compile.log")
    hashes={p.name:digest(p.read_bytes()) for p in obj.glob("*.o")}
    check(len(hashes)==len(bodies),"missing model objects")
    put(d/"objects.json",json.dumps(hashes,indent=2).encode())
    print("PASS compiled",len(hashes),"objects",flush=True)


def compiler(obj):
    return [GCC/"g++.exe","-std=c++17","-Wno-attributes","-O2",
            "-I"+obj.as_posix(),"-I"+INC.as_posix(),"-I"+(INC/"vltstd").as_posix()]


def simulate(d,test):
    obj=d/"obj"
    keys=json.loads((d/"sources.json").read_bytes())
    check(keys=={k:digest(v) for k,v in files().items()},"model sources changed")
    hashes=json.loads((d/"objects.json").read_bytes())
    check(all(digest((obj/k).read_bytes())==v for k,v in hashes.items()),"model objects changed")
    test.mkdir()
    put(test/"nodes.mem",grid.image(grid.stream(grid.fixture(),1)))
    put(test/"commands.bin",request(0xda123456,"live")+request(0xda123456,"history"))
    put(test/DRIVER,(HERE/DRIVER).read_bytes())
    put(test/"combo.cpp",(HERE/"combo.cpp").read_bytes())
    put(test/"link.rsp","".join(f'"{(obj/n).as_posix()}"\n' for n in hashes).encode())
    exe=test/"run.exe"
    execute([*compiler(obj),DRIVER,"@link.rsp","-lpsapi","-o",exe],test,test/"link.log")
    execute([exe],test,test/"simulation.log")
    print((test/"simulation.log").read_text(),flush=True)


def compare(test):
    sys.path.insert(0,str(HERE.parent/"stream"))
    from check_stream import validate_datagram,HEADER,GMII,prefix
    serial=(test/"receipts.bin").read_bytes()
    first,second=reply(serial[:44]),reply(serial[44:])
    check(first["op"]=="live" and not first["busy"] and second["op"]=="history"
          and second["busy"] and all(r["accepted"] and r["live"] and
          r["session_id"]==0xda123456 and r["calib_id"]==0x7f200021 for r in (first,second)),
          "UART receipts")
    expected=prefix()
    def read(path, src):
        frames={}
        stamps={}
        ends=[]
        with path.open("rb") as fh:
            while block:=fh.read(GMII):
                item=validate_datagram(block,expected if src else block[:50])
                (sig,fid,k,count,w,h,cid,epoch,tick,sid,dt,la,lb,flags,q,bits,v,
                 crc,inv,exc,age)=HEADER.unpack_from(item)
                check((sig,count,w,h,cid,epoch,sid,q,bits,v)==
                      (b"OSH4",1800,1280,720,0x7f200021,1,0xda123456,6,20,1),"metric fields")
                check(flags in (0,1) and (k==1799)==bool(flags),"premature terminal")
                slot=frames.setdefault(fid,[])
                check(k==len(slot) and tick==stamps.setdefault(fid,tick),"sequence")
                check(abs(dt+643)<=2 and abs(la-864)<=2 and abs(lb-864)<=2,"DVP timing")
                slot.append(item[64:-4])
                if flags:
                    # Verify the end-to-end frame independently. Equality to
                    # another capture cannot uncover a shared encoder bug.
                    body=b"".join(slot)
                    check(len(body)==1280*720*5//2 and crc32(body)==crc,"frame CRC")
                    words=np.frombuffer(body,dtype=np.uint8).reshape(-1,5)
                    symbols=words[:,:4].copy().view("<u2")
                    q6=symbols & 0x1fff
                    check(np.all(q6<=6144),"reserved LIVE Q6 code")
                    invalid=(q6==0) | (q6==6144)
                    excluded=invalid | ((symbols & 0x6000)!=0x2000)
                    check(inv==np.count_nonzero(invalid) and exc==np.count_nonzero(excluded),
                          "invalid or exclusion count")
                    ends.append((fid,crc,inv,exc))
                    check(666090<=age<=666110,"depth age")
                else:
                    check(not (crc or inv or exc or age),"early status")
        check(list(frames)==[1,2,3,4,5] and [t[0] for t in ends]==[1,2,3,5],"recovery sequence")
        check(all(len(frames[k])==1800 for k in (1,2,3,5)) and 0<len(frames[4])<1800,
              "truncated frame leakage")
        check(all(abs(stamps[k+1]-stamps[k]-647589)<=2 for k in range(1,5)),"cadence")
        return frames,ends,stamps
    reference,ref_meta,_=read(REFERENCE,False)
    frames,ends,stamps=read(test/"wire.bin",True)
    check(ends==ref_meta and all(frames[k]==reference[k] for k in (1,2,3,5)),
          "mismatch vs independent digital reference")
    common=min(len(frames[4]),len(reference[4]))
    check(frames[4][:common]==reference[4][:common],"aborted prefix mismatch")
    result=dict(physical=False,synthetic=True,packets={k:len(v) for k,v in frames.items()},
                good=[t[0] for t in ends],stamps=stamps,reference=digest(REFERENCE.read_bytes()),
                wire=digest((test/"wire.bin").read_bytes()),common_bad_prefix=common)
    entry=test/"result.json"
    body=(json.dumps(result,indent=2)+"\n").encode("ascii")
    if entry.exists():
        check(body==entry.read_bytes(),"changed result")
    else:
        put(entry,body)
    print("PASS",result)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("step",choices=("build","lint","run","audit","all"))
    p.add_argument("--model",default="depth_model")
    p.add_argument("--name",default="depth_result")
    a=p.parse_args()
    check(OUT.resolve()==OUT,"workspace alias")
    for n in (a.model,a.name):
        check(re.fullmatch("[a-z][a-z0-9_]{1,38}",n) and (OUT/n).resolve()==OUT/n,"destination")
    if a.step in ("build","all","lint"):
        build(OUT/a.model,a.step=="lint")
    if a.step in ("run","all"):
        simulate(OUT/a.model,OUT/a.name)
    if a.step in ("run","all","audit"):
        compare(OUT/a.name)
