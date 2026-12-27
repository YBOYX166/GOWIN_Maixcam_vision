"""A/B the DDR writer in the real scheduler under long command-to-data gaps.

Use the already checked synthetic GMII witness as a streaming byte comparator.
No capture, network, physical addresses, controller IP or video recording.
"""
from argparse import ArgumentParser
import json
import re
import subprocess

from packed import HISTORY,BANK,proven
from compare_lab import same_inputs
from report import hashfile
from stage import check,put
from verify import HERE,SOURCES,OUT,CFG,OSS,GCC,INC,ENV,IVL,run


def bench():
    # Do not alter the original scheduled inputs, fault gates or wire trace.
    text=(HERE/"combo.cpp").read_text(encoding="ascii")
    def sub(a,b):
        nonlocal text
        check(text.count(a)==1,"A/B bench marker changed: "+a[:25])
        text=text.replace(a,b)

    sub("unsigned phase=0;","unsigned phase=0,events=0,duration=0;")
    sub(" : 4+picks%23;", """ : 4+picks%23;
        if(writing && n>=16 && (n-16)%BLOCKS==0) {
            stall=duration;
            events++;
        }""")
    sub("std::ofstream wire,reply;","std::ifstream wire;")
    sub('wire(mode+".gmii",std::ios::binary),\n           reply(mode+".uart",std::ios::binary)',
        'wire("../mix.gmii",std::ios::binary)')
    sub("wire.write(reinterpret_cast<char*>(pkt.data()),pkt.size());", """
            std::array<uint8_t,1402> ref;
            check(wire.read(reinterpret_cast<char*>(ref.data()),ref.size()) && pkt==ref,
                  "wire byte changed");
            """)
    sub("if(test==\"isolate\" && frame==10)", """
        if(test=="overflow" && frame==4){
            check((d.fault&4) && !(d.fault&~36u) && d.history_fault==5 && !d.hist_packets &&
                  !d.captured && !d.replayed && !d.done && packets==7200 && !used,
                  "overflow should suppress the whole history and preserve LIVE");
            done=true;
        }else if(test=="isolate" && frame==10)""")
    sub("std::cout<<\"PASS \"<<test", """
        if(test=="mix"){
            check(dram.events==8 && d.peak_writes==63 && d.peak_blocks==8 &&
                  wire.peek()==EOF && packets==432720,"incomplete stress campaign");
        }else check(test=="overflow" && dram.events==1,"unexpected campaign");
        std::cout<<"blocked="<<dram.duration<<" instances="<<dram.events<<" ";
        std::cout<<"PASS "<<test""")
    sub('check(argc==2,"test name");','check(argc==3,"test name and stall cycles");')
    sub("Stream s(argv[1]);s.run();","Stream s(argv[1]);s.dram.duration=std::stoul(argv[2]);s.run();")
    return text.encode("ascii")


def compile_one(work,src,packed):
    work.mkdir()
    top="osh4_transport_v20"
    hdl=[src/p.name for p in SOURCES]+([src/BANK] if packed else [])
    check(any(p.name==HISTORY for p in hdl),"no history")
    put(work/"experiment.cpp",bench())
    obj=work/"model"
    options=dict(creationflags=subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS)
    with (work/"build.log").open("xb") as stream:
        args=dict(stdout=stream,stderr=subprocess.STDOUT,limit=420,**options)
        run([OSS/"bin/iverilog.exe","-g2012","-Wall","-tnull","-s",top,*hdl],IVL,**args)
        run([OSS/"bin/verilator_bin.exe","--cc","--Mdir",obj.as_posix(),"--top-module",top,
             "-Wall","-Wno-PINCONNECTEMPTY","-Wno-UNUSEDSIGNAL","-Wno-SYNCASYNCNET",
             "-Wno-UNUSEDPARAM",*CFG,"-GRAW_ONLY=1'b0",*(p.as_posix() for p in hdl)],**args)
        exe=work/"campaign.exe"
        run([GCC/"g++.exe","-std=c++17","-O2","-Wno-attributes","-DVL_TIME_CONTEXT","-DMIX",
             "-I"+obj.as_posix(),"-I"+INC.as_posix(),"-I"+(INC/"vltstd").as_posix(),
             INC/"verilated.cpp",INC/"verilated_threads.cpp",*sorted(obj.glob("*.cpp")),
             work/"experiment.cpp","-lpsapi","-o",exe],**args)
    return exe


def scenario(home,exe,case,delay):
    log=exe.with_name(case+".log")
    with log.open("xb") as f:
        subprocess.run([exe,case,str(delay)],cwd=home,env=ENV,timeout=2100,
                       creationflags=subprocess.CREATE_NO_WINDOW|subprocess.BELOW_NORMAL_PRIORITY_CLASS,
                       check=True,stdout=f,stderr=subprocess.STDOUT)
    tail=log.read_text(encoding="ascii").splitlines()[-1]
    check(f"PASS {case}" in tail,"simulation incomplete")
    print(tail,flush=True)
    return tail


def start(before,after,target,short):
    da,db,summary=same_inputs(before,after)
    record=json.loads((db/"assembly.json").read_bytes())
    proof=proven(record["recorder"]["name"])
    base=json.loads((OUT/"mix.json").read_bytes())
    ref=OUT/"mix.gmii"
    check(base["physical"] is False and base["packets"]==[392400,40320] and
          ref.resolve()==ref and ref.stat().st_size==1402*432720 and
          hashfile(ref)==base["wire_sha256"],"missing reference. Run verify.py mix first")
    check(re.fullmatch(r"[a-z][a-z0-9_]{1,24}",target),"experiment name")
    home=OUT/target
    check(home.resolve()==home and not home.exists(),"fresh directory required")
    home.mkdir()
    for k in ["frame1.bin","frame2.bin","frame3.bin","runs.csv"]:
        p=OUT/k
        check(p.resolve()==p and p.stat().st_size<=1280*720*8,"synthetic input")
        put(home/k,p.read_bytes())
    old=compile_one(home/"baseline",da/"src",False)
    lost=scenario(home,old,"overflow",2300)
    bank=compile_one(home/"bank",db/"src",True)
    limit=scenario(home,bank,"overflow",6000)
    if short:
        print("Only overflow isolation was tested.")
        return
    passed=scenario(home,bank,"mix",2300)
    check(hashfile(ref)==base["wire_sha256"],"GMII witness changed during run")
    result=dict(physical=False,baseline=lost,packed=passed,overflow=limit,stamp=proof,
                reference=base["wire_sha256"],inputs=summary)
    put(home/"result.json",(json.dumps(result,sort_keys=True,indent=2)+"\n").encode())


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("before")
    p.add_argument("after")
    p.add_argument("name")
    p.add_argument("--short",action="store_true",help="overflow only, no successful replay")
    args=p.parse_args()
    start(args.before,args.after,args.name,args.short)
