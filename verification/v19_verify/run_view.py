"""Single-command station + independent browser throughput evidence.

Requires the dedicated adapter environment, a validated local proof, Node,
Playwright and installed Edge. The isolated client does not use the desktop.
"""
import argparse
from contextlib import contextmanager, nullcontext
import ctypes as ct
from hashlib import sha256
import json
import math
import os
import re
import shutil
import subprocess as sp
import sys
import tempfile
import time

from dev_roll import ROOT, DRIVER, require, OUT, save
from dev_pixels import RESULTS, get, stamp
import verify_chain
import core_load
from wire_watch import Watch
from panel_watch import Watch as PanelWatch


class ClientError(RuntimeError):
    """Only fixed reason codes and a local receipt basename may reach the CLI."""


@contextmanager
def owned_client(child):
    """Scope the kill-on-close limit to one blocked, self-created Node child."""
    if os.name != "nt":  # Offline synthetic tests don't need Win32.
        yield lambda deadline: time.monotonic() <= deadline
        return
    size, u32 = ct.c_size_t, ct.c_uint32

    class Basic(ct.Structure):
        _fields_ = [("times",ct.c_int64*2),("flags",u32),("workset",size*2),
                    ("active",u32),("affinity",size),("classes",u32*2)]

    class Extended(ct.Structure):
        _fields_ = [("basic",Basic),("io",ct.c_uint64*6),("memory",size*4)]

    class Accounting(ct.Structure):
        _fields_ = [("times",ct.c_int64*4),("page_faults",u32),("total",u32),
                    ("active",u32),("limited",u32)]

    win = ct.WinDLL("kernel32",use_last_error=True)
    win.CreateJobObjectW.restype = ct.c_void_p
    handle = ct.c_void_p(win.CreateJobObjectW(None,None))
    if not handle:
        raise ct.WinError(ct.get_last_error())
    try:
        limits = Extended()
        limits.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        # JobObjectExtendedLimitInformation. Never open a process by name or PID.
        if not win.SetInformationJobObject(handle,9,ct.byref(limits),ct.sizeof(limits)) or not (
                win.AssignProcessToJobObject(handle,ct.c_void_p(int(child._handle)))):
            raise ct.WinError(ct.get_last_error())
        def drained(deadline):
            # Query only this anonymous job. Closing the last handle can
            # terminate descendants, so establish quiescence *before* close.
            end = min(deadline,time.monotonic()+2.)
            counts = Accounting()
            while time.monotonic() < end:
                if not win.QueryInformationJobObject(handle,1,ct.byref(counts),ct.sizeof(counts),None):
                    raise ct.WinError(ct.get_last_error())
                if counts.active == 0:
                    return counts.total >= 1 and counts.limited == 0
                time.sleep(.02)
            return False
        yield drained
    finally:
        if not win.CloseHandle(handle):
            raise ct.WinError(ct.get_last_error())


def supervise(command, maximum, flags):
    """A descendant holding stdout open cannot extend the client deadline."""
    code = issue = None
    # stdout contains only steps, numeric summaries and a capture reference.
    # Do not keep browser error text, launch arguments or environment details.
    with tempfile.TemporaryFile() as output:
        child = None
        try:
            child = sp.Popen(command,cwd=ROOT,stdin=sp.PIPE,stdout=output,stderr=sp.DEVNULL,
                             env=dict(os.environ,PG200_CLIENT_GATE="1"),creationflags=flags)
            with owned_client(child) as drained:
                deadline = time.monotonic()+maximum
                with child.stdin:
                    child.stdin.write(b"GO\n")
                code = child.wait(timeout=maximum)
                if code == 0 and not drained(deadline):
                    issue = "client_descendants"
        except sp.TimeoutExpired:
            issue = "client_timeout"
        except (OSError,ValueError,AttributeError):
            issue = "client_isolation"
        finally:
            if child is not None:
                try:
                    if child.poll() is None:
                        child.kill()  # Only our Node handle, including failed job assignment.
                    child.wait(timeout=5)
                    child.stdin.close()
                except (OSError,sp.TimeoutExpired):
                    issue = "client_cleanup"
        output.seek(0)
        return code, issue, output.read().decode("utf-8","replace")


STEPS = {"start","launched","connected","first","measuring","finished","captured",
         "quiesced","disconnected","exited","drained","abnormal",
         "closing","detached","closed","pageblocked","browserblocked","pagefailed","browserfailed"}


def check_client(code, issue, output, seconds, views, worker, pipeline, lead):
    steps = [(key,int(ms)) for key,ms in re.findall(r"^client-step ([a-z]+) (\d{1,9})\s*$",output,re.M)
             if key in STEPS]
    names = [k for k,_ in steps]
    audit = dict(client_steps=steps,returncode=code,requested_seconds=seconds,
                 views=views,worker=worker,pipeline=pipeline,lead=lead)
    if "abnormal" in names and not issue:
        issue = "abnormal_edge_exit"
    if issue=="client_timeout" or (code==74 and not issue):
        if "closed" in names:
            issue = "client_exit_timeout"
        elif "detached" in names:
            issue = next((failure for step,failure in (
                ("disconnected","browser_close_timeout"),("exited","edge_exit_timeout"),
                ("drained","pipe_drain_timeout")) if step not in names),"browser_cleanup_timeout")
        elif "closing" in names:
            issue = "page_close_timeout"
        else:
            issue = "client_timeout"
    if not issue and code != 0:
        issue = next((k+"_close_failed" for k in ("page","browser") if k+"failed" in names),
                     "client_rejected")
    records = re.findall(r"^client-draft diagnostic_(browser_\d{17}\.json) ([0-9a-f]{64})\s*$",output,re.M)
    if len(records)==1:
        browser, digest = records[0]
        name = "diagnostic_"+browser
        audit.update(diagnostic=name,diagnostic_sha=digest)
    if issue:
        return dict(audit,reason=issue),None
    try:
        ticks = dict(steps)
        require(len(records)==1 and output.splitlines()[-1]==browser
                and names[:3]==["start","launched","connected"]
                and names[-8:-4]==["captured","closing","quiesced","detached"] and names[-1]=="closed"
                and sorted(names[-4:-1])==["disconnected","drained","exited"]
                and names.index("exited") < names.index("drained")
                and ticks["detached"]-ticks["closing"]<=8000
                and ticks["disconnected"]-ticks["detached"]<=8000
                and ticks["closed"]-ticks["detached"]<=20000
                and [k for k in names[3:-8] if k!="first"]==["measuring","finished"]*len(views)
                and all(a[1]<=b[1] for a,b in zip(steps,steps[1:])), "client lifecycle")
        draft = OUT/name
        require(draft.resolve(strict=True)==draft,"redirected capture")
        raw = draft.read_bytes()
        require(sha256(raw).hexdigest()==digest,"changed capture")
        body = json.loads(raw)
        result = body["report"]
        require(body["qualified"] is False and body["images"] is False and body["seconds"]==seconds
                and body["views"]==list(views) and result["images"] is False and not result["scriptErrors"]
                and result["mode"]=="isolated-headless-animation-frame", "unverified capture")
        for key,item in zip(views,result["views"],strict=True):
            v, s = item["trace"],item["summary"]
            require(v["view"]==s["view"]==key and v["thread"] is worker and v["pipeline"] is pipeline
                    and v["lead"] is lead and v["duration"]==seconds*1000
                    and math.isfinite(v["elapsed"]) and v["elapsed"]>=v["duration"]
                    and len(v["before"])==len(v["after"])==8 and v["before"][-1][1]<=v["start"]
                    and v["after"][0][0]>=v["start"]+v["duration"], "incomplete window")
        result["shutdown"] = dict(page_ms=ticks["detached"]-ticks["closing"],
            quiesce_ms=ticks["quiesced"]-ticks["closing"],
            edge_exit_code=0,win_job_empty=True if os.name=="nt" else None,
            **{k+"_ms":ticks[k]-ticks["detached"] for k in ("disconnected","exited","drained","closed")})
        payload = json.dumps(result,allow_nan=False,separators=(",",":")).encode("ascii")
    except (ValueError,TypeError,KeyError,IndexError,OSError,OverflowError):
        return dict(audit,reason="invalid_client_report"),None
    return audit,(browser,payload)


def run(proof, seconds, views, worker, reader, port, legacy_surface=False, pipeline=False,
        nic=False, query_com9=False, lead=False, cores=False, split_surface=False):
    require(not cores or nic, "processor sampling requires NIC counters")
    require(not split_surface or not legacy_surface, "split surface needs the chart")
    require(re.fullmatch(r"proof19_\d{8}_\d{6}_\d{6}", proof), "qualification name")
    require(12 <= seconds <= 840 and len(views)*seconds <= 840, "trace limited to 840 seconds")
    require(1024 <= port <= 65535, "invalid port")
    node = shutil.which("node")
    require(node, "Node required")
    flags = getattr(sp, "CREATE_NO_WINDOW", 0)
    sp.run([node,"-p","typeof(require('playwright').chromium.launch)==='function' || process.exit(1)"],
           check=True, stdout=sp.DEVNULL, stderr=sp.DEVNULL, timeout=12, creationflags=flags)
    maximum = 50+(seconds+4)*len(views)
    command = [sys.executable,"-s","-B","-X","utf8","-u",str(ROOT/"verification/v11_verify/contest_studio.py"),
               "--trial19",proof,"--reader",reader,"--port",str(port),"--live-only","--seconds",str(maximum)]
    if not legacy_surface:
        command.append("--chart")
    if split_surface:
        command.append("--split-surface")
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
                    raise RuntimeError("failed start, see "+log.name)
                if station and "http://127.0.0.1:"+str(port)+"/" in body:
                    break
                require(time.monotonic()<deadline,"startup timeout")
                time.sleep(.1)
            start = get(RESULTS/station/"start.json")
            require(start["trial19"]==proof and start["registered"] and not start["history"], "trial mismatch")
            require(start.get("split_surface",False)==split_surface, "surface mode")
            print("station",station,"local only",flush=True)
            with (core_load.Watch() if cores else nullcontext()) as cpus, \
                    (PanelWatch(start["binding"]) if query_com9 else nullcontext()) as panel, \
                    (Watch() if nic else nullcontext()) as counters:
                code, issue, output = supervise(test,maximum,flags)
                audit, capture = check_client(code,issue,output,seconds,views,worker,pipeline,lead)
                if capture is None:
                    failure = save("aborted_view",dict(audit,station=station,proof=proof,
                        qualified=False,split_surface=split_surface,images=False,
                        wire=counters.samples[:] if nic else None,
                        panel_snapshots=len(panel.rows) if query_com9 else 0))
                    raise ClientError(audit["reason"]+" "+failure)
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
    browser,payload = capture
    # Release the original schema only after both children have exited cleanly.
    with (OUT/browser).open("xb") as stream:
        stream.write(payload)
    (OUT/audit["diagnostic"]).unlink()
    for key,ms in audit["client_steps"]:
        print("client-step",key,ms)
    for entry in json.loads(payload)["views"]:
        print(json.dumps(entry["summary"],separators=(",",":")))
    print(browser,flush=True)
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
    p.add_argument("--split-surface",action="store_true",help="Schedule the chart as a same-frame auxiliary")
    p.add_argument("--views",nargs="+",choices=("depth","left","right","raw","disp","depth-xyz",
                   "depth-full","xyz","full"),default=["depth"])
    try:
        run(**vars(p.parse_args()))
    except ClientError as exc:
        p.exit(1,str(exc)+"\n")
    except Exception as exc:
        p.exit(1,"station trial failed ("+type(exc).__name__+")\n")
