"""Sealed, single-stage PDS runner. No bitstream, no device, no global settings."""
from argparse import ArgumentParser
import json
import os
import re
import shutil
import subprocess
import time

from io_stage import inspect,TOP,stage,put,digest,check
from io_route import fresh
from io_job import launch,system
from report import hashfile

STEPS=("map","place","route","opt","timing")
DIRS=("map","place_cli","route","opt","timing")
RUN=(("compile","synthesize","dev_map"),("place",),("route",),("route_optimize",),("report_timing",))
FLOOR=((2816,10240),(2816,10000),(2816,10240),(2816,10240),(2816,10000))
PRJ="prj_tasks/pnr_1/"
ADFS=(PRJ+"device_map/"+TOP+"_map.adf",*(PRJ+"place_route/"+TOP+"_"+x+".adf"
       for x in ("plc","route","pnr")),PRJ+"report_timing/"+TOP+".rtr")


def tcl_for(d,i):
    original=(d/"route.tcl").read_text(encoding="utf8").splitlines()
    check(original[:2]==["set work [file dirname [info script]]","cd $work"]
          and original[-6:-1]==["dev_map","place -gplace_seed 2","route","route_optimize",
                                "report_timing -report_io_datasheet"],"source action sequence")
    body=["cd {"+d.as_posix()+"}"]
    if not i:
        body+=original[2:-5]
    else:
        # PDS Shell build 211867 rejects the GUI-only -in_process switch
        # for open_project. The shell already runs this command in-process.
        body+=["open_project {"+(d/"combo.pds").as_posix()+"}"]
        action=original[-6+i]
        option="-input_place_db_file" if i==2 else "-input_db_file"
        body+=[action+" "+option+" {"+(d/ADFS[i-1]).as_posix()+"}"]
    body+=["save_project",'puts "IO_STAGE_OK_'+STEPS[i]+'"']
    if i==4:
        body.append(original[-1])
    check(not any("gen_bit" in row or "force_to_run" in row or (i and "-force" in row)
                  for row in body),"unsafe flow command")
    return ("\n".join(body)+"\n").encode("utf8")


def require_path(p):
    check(p.resolve(strict=True)==p and p.is_file() and p.stat().st_size>0,"missing output "+p.name)
    return hashfile(p)


def verify(d,m,i):
    state=None
    for n in range(i):
        folder=d/"steps"/DIRS[n]
        state=json.loads((folder/"verified.json").read_bytes())
        check(state["stage"]==n and state["recipe"]==m["recipe_sha256"]
              and state["db"]==require_path(d/ADFS[n])
              and state["log"]==require_path(folder/"console.log")
              and state["pressure"]==require_path(folder/"private.csv")
              and state["impl"]==require_path(folder/"impl.tcl")
              and (folder/"run.tcl").read_bytes()==tcl_for(d,n),"stage evidence changed")
    if i:
        check(state["project"]==require_path(d/"combo.pds"),"reopened project changed")


def resources(i,wait):
    start=time.monotonic()
    while True:
        a,b,_,_=system()
        if a>=FLOOR[i][0] and b>=FLOOR[i][1]:
            break
        check(time.monotonic()-start<wait,"insufficient memory headroom, no stage started")
        time.sleep(3)
    check(shutil.disk_usage(stage.OUT).free>>30>=10,"disk headroom")
    subprocess.run(["powershell.exe","-NoProfile","-Command",
        "if(Get-Process -Name pds_shell -ErrorAction SilentlyContinue){throw 'PDS in use'}"],
        creationflags=subprocess.CREATE_NO_WINDOW,check=True,timeout=20)
    print("stage",STEPS[i],"physical, commit available",a,b,flush=True)


def execute(name,i,wait):
    d,m=inspect(name)
    target=d/"steps"/DIRS[i]
    check(target.resolve()==target and not target.exists(),"fresh stage required")
    resources(i,wait)
    if i==0:
        fresh(name)
        check(not (d/"combo.pds").exists(),"existing project")
    else:
        verify(d,m,i)
    check(not (d/ADFS[i]).exists(),"output exists")
    root=stage.PDS
    binary=(root if root.name.lower()=="bin" else root/"bin")/"pds_shell.exe"
    check(binary.is_file(),"missing local PDS")
    a,b,_,_=system()
    check(a>=FLOOR[i][0] and b>=FLOOR[i][1],"headroom changed")
    target.mkdir(parents=True)
    temp=target/"temp"
    temp.mkdir()
    env=dict(os.environ,TEMP=str(temp),TMP=str(temp),TMPDIR=str(temp))
    script=target/"run.tcl"
    put(script,tcl_for(d,i))
    with (target/"console.log").open("xb") as log, (target/"private.csv").open(
            "x",encoding="ascii",newline="") as counters:
        state=launch([binary,"-file",script.as_posix()],target,log,counters,env)
    print(state,flush=True)
    put(target/"memory.json",(json.dumps(state,indent=2)+"\n").encode("ascii"))
    check(not state["aborted"],"STOP only this private job due to sustained <=2048 MiB commit")
    check(not state["status"],"PDS exit status")
    body=(target/"console.log").read_text(encoding="utf8",errors="replace")
    actions=re.findall(r"^Action (\w+): Real time elapsed",body,re.M)
    check(not re.search(r"^E:",body,re.M) and actions==list(RUN[i])
          and "IO_STAGE_OK_"+STEPS[i] in body,"review stage actions and output")
    require_path(d/"impl.tcl")
    put(target/"impl.tcl",(d/"impl.tcl").read_bytes())
    witness=dict(stage=i,recipe=m["recipe_sha256"],db=require_path(d/ADFS[i]),
                 project=require_path(d/"combo.pds"),log=require_path(target/"console.log"),
                 impl=require_path(target/"impl.tcl"),pressure=require_path(target/"private.csv"))
    put(target/"verified.json",(json.dumps(witness,indent=2)+"\n").encode("ascii"))
    verify(d,m,i+1)
    print("PASS stage",STEPS[i],"available",system()[:2],flush=True)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("stage",choices=STEPS)
    parser.add_argument("--run",action="store_true")
    parser.add_argument("--wait",type=int,default=0)
    args=parser.parse_args()
    idx=STEPS.index(args.stage)
    check(0<=args.wait<=900,"invalid resource timeout")
    if args.run:
        execute(args.name,idx,args.wait)
    else:
        dest,manifest=inspect(args.name)
        verify(dest,manifest,idx)
        print("PASS input manifest. No PDS invoked.",len(tcl_for(dest,idx)),"bytes")
