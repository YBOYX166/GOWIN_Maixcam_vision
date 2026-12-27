"""Run one isolated offline RAW route. Never generate/program an image."""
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
    expected=panel_sources()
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


class Memory(ctypes.Structure):
    _fields_=[("length",wintypes.DWORD),("load",wintypes.DWORD)]+[
        (n,ctypes.c_uint64) for n in ("total","phys","swap","commit","virtual","avail","extra")]

def memory():
    x=Memory()
    x.length=ctypes.sizeof(Memory)
    check(ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(x))!=0,"memory API")
    return x.phys//(1<<20),x.commit//(1<<20)


def resources():
    phys,commit=memory()
    free=shutil.disk_usage(OUT).free>>30
    print(f"available physical {phys} MiB, commit {commit} MiB, disk {free} GiB",flush=True)
    # Preserve room for other tasks. The reserve applies before launch;
    # log concurrent pressure in case another application later grows.
    check(phys>=3328 and commit>=5632 and free>=10,"insufficient headroom")
    subprocess.run(["powershell.exe","-NoProfile","-Command",
                    "if(Get-Process -Name pds_shell -ErrorAction SilentlyContinue){throw 'PDS already in use'}"],
                   check=True,creationflags=subprocess.CREATE_NO_WINDOW,timeout=30)


def execute(name):
    directory,record=inspect(name)
    check(not (directory/"route.log").exists() and not (directory/"prj_tasks").exists(),
          "use a new isolated project")
    resources()
    shell=Path(os.environ.get("PDS_SHELL", (PDS if PDS.name.lower()=="bin" else PDS/"bin")/"pds_shell.exe"))
    check(shell.is_file(),"PDS shell missing")
    scratch=directory/"temp"
    scratch.mkdir()
    env=dict(os.environ,TEMP=str(scratch),TMP=str(scratch),TMPDIR=str(scratch))
    start=time.monotonic()
    with (directory/"route.log").open("xb") as log, (directory/"pressure.csv").open("x",encoding="ascii") as mem:
        mem.write("elapsed,phys_mib,commit_mib\n")
        with subprocess.Popen([shell,"-file",(directory/"route.tcl").as_posix()],
                              env=env,cwd=directory,stdout=log,stderr=subprocess.STDOUT,
                              creationflags=subprocess.CREATE_NO_WINDOW|subprocess.BELOW_NORMAL_PRIORITY_CLASS) as p:
            while True:
                phys,commit=memory()
                mem.write(f"{int(time.monotonic()-start)},{phys},{commit}\n");mem.flush()
                try:
                    p.wait(20)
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
    p.add_argument("--route",action="store_true",help="explicitly run PDS once")
    args=p.parse_args()
    if args.route:
        execute(args.name)
    else:
        inspect(args.name)
        print("PASS isolated RAW project integrity. No build started.")
