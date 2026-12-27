"""Run one isolated RAW or explicit timing-only route. No bitstream or programming."""
from __future__ import annotations

from argparse import ArgumentParser
import ctypes
from ctypes import wintypes
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

from stage import OUT, TOP, PDS, project, stamp, panel_sources, apply_settings, private_ip, constraints, digest, check


def inspect(name):
    check(re.fullmatch(r"[a-z][a-z0-9_-]{1,42}",name),"invalid stage name")
    directory=OUT/name
    check(directory.resolve()==directory and directory.is_dir(),"missing or aliased project")
    manifest=json.loads((directory/"assembly.json").read_bytes())
    src=directory/"src"
    check(src.resolve()==src and manifest["top"]==TOP and manifest["profile"]=="raw","RAW target required")
    params=manifest["settings"]
    check(params["ENABLE"]==params["RAW_ONLY"]==params["ENABLE_HISTORY"]==1,"wrong target")
    expected=panel_sources(manifest.get("dual_only",False),params["MODE"]==3)
    settings={k:v for k,v in params.items() if k!="BUILD_ID"}
    fdc,pins=constraints()
    seed=manifest["seed"]
    seal=stamp(expected,settings,fdc,seed)
    check(seal==manifest["recipe_sha256"] and params["BUILD_ID"]==int(seal[:8],16),"stage drift")
    expected[TOP+".v"]=apply_settings(expected[TOP+".v"],params)
    expected.update(private_ip())
    check(manifest["sources"]=={k:digest(b) for k,b in expected.items()},"wrong source recipe")
    check(all((src/n).resolve()==src/n and (src/n).read_bytes()==b for n,b in expected.items()),"source drift")
    check(pins==manifest["pins"] and (src/"pg200.fdc").read_bytes()==fdc and
          manifest["fdc_hash"]==digest(fdc),"FDC integrity")
    route=(directory/"route.tcl").read_bytes()
    check(route==project(directory,expected,seed,manifest.get("io_tables",False)) and
          digest(route)==manifest["tcl_hash"],"unverified Tcl")
    check(digest((directory/"link.bin").read_bytes())==manifest["test_frame"],"header witness")
    return directory,manifest


def select(name,lab=False):
    if lab:
        from lab_timing import inspect_lab
        return inspect_lab(name)
    return inspect(name)


class Memory(ctypes.Structure):
    _fields_=[("length",wintypes.DWORD),("load",wintypes.DWORD)]+[
        (n,ctypes.c_uint64) for n in ("total","phys","swap","commit","virtual","avail","extra")]

def memory():
    x=Memory()
    x.length=ctypes.sizeof(Memory)
    check(ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(x))!=0,"memory API")
    return x.phys//(1<<20),x.commit//(1<<20)


def next_cap(limit,phys,seconds_since_change):
    # A stage transition may add memory faster than the 20 s journal.
    # Release pages promptly under pressure, regain space more slowly.
    if phys<1920 and seconds_since_change>=2:
        shortfall=((2048-phys+63)//64)*64
        return max(1024,limit-min(768,shortfall))
    if phys>2688 and seconds_since_change>=20:
        return min(2048,limit+128)
    return limit


def resources(lab=False,wait_free=0):
    deadline=time.monotonic()+wait_free
    phys,commit=memory()
    while (phys<3328 or commit<(8704 if lab else 5632)) and time.monotonic()<deadline:
        time.sleep(1)
        phys,commit=memory()
    free=shutil.disk_usage(OUT).free>>30
    print(f"available physical {phys} MiB, commit {commit} MiB, disk {free} GiB",flush=True)
    # Preserve room for other tasks. The reserve applies before launch;
    # log concurrent pressure in case another application later grows.
    check(phys>=3328 and commit>=(8704 if lab else 5632) and free>=10,"insufficient headroom")
    subprocess.run(["powershell.exe","-NoProfile","-Command",
                    "if(Get-Process -Name pds_shell -ErrorAction SilentlyContinue){throw 'PDS already in use'}"],
                   check=True,creationflags=subprocess.CREATE_NO_WINDOW,timeout=30)


def execute(name,lab=False,wait_free=0):
    check(type(wait_free) is int and 0<=wait_free<=600,"invalid resource wait")
    directory,record=select(name,lab)
    resources(lab,wait_free)
    # PDS needs -force because src is already present. Never let the flag
    # operate on an existing project or on an arbitrary working directory.
    allow={"src","assembly.json","ddr_ports.v","link.vh","link.vvp","link.log",
           "link.bin","route.tcl"}
    files=set(record["sources"])|{"pg200.fdc"}
    if lab:
        files.add("nodes.mem")
    check({p.name for p in directory.iterdir()}==allow and
          all(p.resolve()==p for p in directory.iterdir()) and
          {p.name for p in (directory/"src").iterdir()}==files,
          "use a new isolated project")
    job=None
    if lab:
        check(__name__=="__main__","dedicated CLI process required")
        from job import Runner
        job=Runner()
        deadline=time.monotonic()+wait_free
        phys,commit=memory()
        while (phys<3328 or commit<8704) and time.monotonic()<deadline:
            time.sleep(1)
            phys,commit=memory()
        check(phys>=3328 and commit>=8704,"insufficient headroom at launch")
        cap=min(2048,(phys-2048)//64*64)
        check(cap>=1280,"insufficient guarded resident allowance")
        print("Lab child working-set target",cap,"MiB",flush=True)
    shell=Path(os.environ.get("PDS_SHELL", (PDS if PDS.name.lower()=="bin" else PDS/"bin")/"pds_shell.exe"))
    check(shell.is_file(),"PDS shell missing")
    scratch=directory/"temp"
    scratch.mkdir()
    env=dict(os.environ,TEMP=str(scratch),TMP=str(scratch),TMPDIR=str(scratch))
    start=time.monotonic()
    with (directory/"route.log").open("xb") as log, (directory/"pressure.csv").open("x",encoding="ascii") as mem:
        mem.write("elapsed,phys_mib,commit_mib"+(",cap_mib,members" if job else "")+"\n")
        with subprocess.Popen([shell,"-file",(directory/"route.tcl").as_posix()],
                              env=env,cwd=directory,stdout=log,stderr=subprocess.STDOUT,
                              creationflags=subprocess.CREATE_NO_WINDOW|subprocess.BELOW_NORMAL_PRIORITY_CLASS) as p:
            last=-20
            last_change=0
            while True:
                phys,commit=memory()
                elapsed=int(time.monotonic()-start)
                if job:
                    # The PDS CLI launches the next worker for each phase.
                    # Limit only members of this newly created private job.
                    target=next_cap(cap,phys,elapsed-last_change)
                    if target!=cap:
                        cap=target
                        last_change=elapsed
                    members=job.limit(cap)
                if elapsed>=last+20:
                    last=elapsed
                    extra=f",{cap},{members}" if job else ""
                    mem.write(f"{elapsed},{phys},{commit}{extra}\n");mem.flush()
                try:
                    p.wait(.5 if job else 20)
                    break
                except subprocess.TimeoutExpired:
                    pass
            check(p.returncode==0,"PDS exited with an error, see the private log")
    check(b"OSH4 PG200 OFFLINE PNR FINISHED" in (directory/"route.log").read_bytes(),
          "PDS did not reach the final marker")
    print(f"Route ended after {time.monotonic()-start:.1f}s. Inspect all reports before qualification.")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("--lab",action="store_true",help="timing-only synthetic depth, never physical")
    p.add_argument("--wait-free",type=int,default=0,help="wait up to 600 s for local memory")
    p.add_argument("--route",action="store_true",help="explicitly run PDS once")
    args=p.parse_args()
    if args.route:
        execute(args.name,args.lab,args.wait_free)
    else:
        select(args.name,args.lab)
        print("PASS isolated project integrity. No build started.")
