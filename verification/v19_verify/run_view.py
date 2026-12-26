"""Single-command station + independent browser throughput evidence.

Requires the dedicated adapter environment, a validated local proof, Node,
Playwright and installed Edge. The isolated client does not use the desktop.
"""
import argparse
from contextlib import nullcontext
import re
import shutil
import subprocess as sp
import sys
import time

from dev_roll import ROOT, DRIVER, require, OUT, save
from dev_pixels import RESULTS, get, stamp
import verify_chain
import core_load
from wire_watch import Watch
from panel_watch import Watch as PanelWatch


def run(proof, seconds, views, worker, reader, port, legacy_surface=False, pipeline=False,
        nic=False, query_com9=False, lead=False, cores=False):
    require(not cores or nic, "processor sampling requires NIC counters")
    require(re.fullmatch(r"proof19_\d{8}_\d{6}_\d{6}", proof), "qualification name")
    require(12 <= seconds <= 840 and len(views)*seconds <= 840, "trace limited to 840 seconds")
    require(1024 <= port <= 65535, "invalid port")
    node = shutil.which("node")
    require(node, "Node required")
    flags = getattr(sp, "CREATE_NO_WINDOW", 0)
    sp.run([node,"-p","typeof(require('playwright').chromium.launch)==='function' || process.exit(1)"],
           check=True, stdout=sp.DEVNULL, timeout=12, creationflags=flags)
    maximum = 50+(seconds+4)*len(views)
    command = [sys.executable,"-s","-B","-X","utf8","-u",str(ROOT/"verification/v11_verify/contest_studio.py"),
               "--trial19",proof,"--reader",reader,"--port",str(port),"--live-only","--seconds",str(maximum)]
    if not legacy_surface:
        command.append("--chart")
    test = [node,str(DRIVER/"present.cjs"),str(port),str(seconds)]
    require(not (worker and pipeline), "choose one client")
    require(not lead or pipeline, "--lead requires --pipeline")
    if pipeline:
        test.append("--lead" if lead else "--pipeline")
    if worker:
        test.append("--worker")
    test.extend(views)
    log = OUT/("station_"+stamp()+".log")
    station = None
    with log.open("xb") as out:
        srv = sp.Popen(command, cwd=ROOT, stdout=out, stderr=sp.STDOUT, creationflags=flags)
        try:
            deadline = time.monotonic()+100.
            while True:
                body = log.read_text(encoding="utf-8",errors="replace")
                match = re.search(r"^contest_\d{8}_\d{6}_\d{6}\b",body,re.M)
                if match:
                    station=match.group()
                if srv.poll() is not None:
                    raise RuntimeError("failed start "+body[-300:])
                if station and "http://127.0.0.1:"+str(port)+"/" in body:
                    break
                require(time.monotonic()<deadline,"startup timeout")
                time.sleep(.1)
            start = get(RESULTS/station/"start.json")
            require(start["trial19"]==proof and start["registered"] and not start["history"], "trial mismatch")
            print("station",station,"local only",flush=True)
            with (core_load.Watch() if cores else nullcontext()) as cpus, \
                    (PanelWatch(start["binding"]) if query_com9 else nullcontext()) as panel, \
                    (Watch() if nic else nullcontext()) as counters:
                try:
                    cp = sp.run(test, cwd=ROOT, capture_output=True, encoding="utf-8", errors="replace",
                                timeout=maximum, creationflags=flags)
                except sp.TimeoutExpired as exc:
                    # Keep only allow-listed client progress events. An incomplete
                    # run is never submitted for verification as a shorter pass.
                    output = exc.stdout or b""
                    if isinstance(output, bytes):
                        output = output.decode("utf-8", "replace")
                    steps = re.findall(r"^client-step ([a-z]+) (\d+)\s*$", output, re.M)
                    save("aborted_view",dict(station=station,proof=proof,qualified=False,
                         reason="client_timeout", requested_seconds=seconds, client_steps=steps,
                         views=views, lead=lead, wire=counters.samples[:] if nic else None,
                         panel_snapshots=len(panel.rows) if query_com9 else 0, images=False))
                    raise RuntimeError("client timeout "+str(steps)) from exc
            print(cp.stdout.strip(),flush=True)
            if cp.returncode:
                save("aborted_view",dict(station=station,proof=proof,qualified=False,
                    returncode=cp.returncode,requested_seconds=seconds,
                    wire=counters.samples if nic else None,images=False,
                    panel_snapshots=len(panel.rows) if query_com9 else 0))
                raise RuntimeError("browser "+cp.stderr[-340:])
            browser = cp.stdout.strip().splitlines()[-1]
        finally:
            if station and srv.poll() is None:
                (RESULTS/station/"stop").touch(exist_ok=True)
            try:
                srv.wait(timeout=20 if station else maximum+20)
            except sp.TimeoutExpired:
                # Own finite-duration child only. It is safer to let it
                # drain the stream than orphan the isolated UDP collector.
                srv.wait(timeout=maximum+30)
                raise
        require(srv.returncode==0,"station failed, see "+log.name)
    system_load = cpus.seal() if cores else None
    return verify_chain.run(station,browser,counters.seal(station,browser,system_load) if nic else None,
                            panel.seal(station,browser) if query_com9 else None)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("proof")
    p.add_argument("--seconds",type=int,default=20)
    p.add_argument("--port",type=int,default=18719)
    p.add_argument("--reader",choices=("direct","iocp","wide"),default="iocp")
    p.add_argument("--worker",action="store_true")
    p.add_argument("--pipeline",action="store_true")
    p.add_argument("--lead",action="store_true",help="Overlap one GET from the current frame header")
    p.add_argument("--nic",action="store_true",help="Sample isolated port from PG200_ADAPTER")
    p.add_argument("--cores",action="store_true",help="Read Windows per-CPU PDH counters with --nic")
    p.add_argument("--query-com9",action="store_true",help="Include C1/D1 and read-only HDMI op=0 probes")
    p.add_argument("--legacy-surface",action="store_true")
    p.add_argument("--views",nargs="+",choices=("depth","left","right","raw","disp","depth-xyz",
                   "depth-full","xyz","full"),default=["depth"])
    run(**vars(p.parse_args()))
