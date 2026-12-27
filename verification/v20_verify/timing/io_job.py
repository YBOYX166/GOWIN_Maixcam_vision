"""Measure one private Windows process tree, with a local emergency stop.

The worker blocks on a private pipe until enrolled. The observer and every
pre-existing process stay outside the unnamed job. No system settings change.
"""
from __future__ import annotations

from ctypes import c_uint64,c_size_t,byref,sizeof,Structure,POINTER,c_void_p
from ctypes.wintypes import DWORD,BOOL,HANDLE
import csv
import io
import os
from pathlib import Path
import subprocess
import sys
import time

from io_stage import check
import job
from route import next_cap

MB=1<<20


class Basic(Structure):
    _fields_=[("user",c_uint64),("job",c_uint64),("flags",DWORD),("low",c_size_t),
              ("high",c_size_t),("count",DWORD),("affinity",c_size_t),
              ("priority",DWORD),("scheduling",DWORD)]


class Extended(Structure):
    _fields_=[("basic",Basic),("io",c_uint64*6),("process",c_size_t),
              ("limit",c_size_t),("peak",c_size_t),("job_peak",c_size_t)]


class Counts(Structure):
    _fields_=[("size",DWORD),("faults",DWORD),("peak_ws",c_size_t),("ws",c_size_t),
              ("pool",c_size_t*4),("pages",c_size_t),("peak",c_size_t),("private",c_size_t)]


class Perf(Structure):
    _fields_=[("size",DWORD),("used",c_size_t),("limit",c_size_t),("peak",c_size_t),
              ("phys",c_size_t),("free",c_size_t),("cache",c_size_t),("kernel",c_size_t*3),
              ("page",c_size_t),("handles",DWORD),("processes",DWORD),("threads",DWORD)]


query=job.api("QueryInformationJobObject",BOOL,HANDLE,DWORD,POINTER(Extended),DWORD,c_void_p)
configure=job.api("SetInformationJobObject",BOOL,HANDLE,DWORD,POINTER(Extended),DWORD)
stop=job.api("TerminateJobObject",BOOL,HANDLE,DWORD)
metric=job.api("K32GetProcessMemoryInfo",BOOL,HANDLE,POINTER(Counts),DWORD)
performance=job.api("K32GetPerformanceInfo",BOOL,POINTER(Perf),DWORD)
EXTENDED=9
KILL_ON_CLOSE=0x2000


def system():
    p=Perf()
    p.size=sizeof(p)
    job.ok(performance(byref(p),sizeof(p)))
    check(p.page>0 and 0<p.used<=p.limit and 0<=p.free<=p.phys,"invalid performance counters")
    return (p.free*p.page//MB,(p.limit-p.used)*p.page//MB,p.used*p.page//MB,p.limit*p.page//MB)


class Stage(job.Runner):
    def __init__(self):
        self.handle=job.ok(job.create_job(None,None))
        state=Extended()
        state.basic.flags=KILL_ON_CLOSE
        job.ok(configure(self.handle,EXTENDED,byref(state),sizeof(state)))
        check(not self.children(),"unexpected job membership")

    def children(self):
        tree=job.Children()
        job.ok(job.job_list(self.handle,job.BASIC_PROCESS_ID_LIST,byref(tree),sizeof(tree),None))
        ids=set(tree.pids[:tree.used])
        check(tree.all==tree.used and os.getpid() not in ids,"observer not isolated")
        return ids

    def measurements(self):
        usage=resident=0
        members=[]
        for pid in self.children():
            h=job.open_process(0x0400|0x0010,False,pid)
            if not h:
                if pid not in self.children():
                    continue
                raise OSError("cannot inspect current build worker")
            try:
                member=BOOL()
                job.ok(job.is_member(h,self.handle,byref(member)))
                if not member.value:
                    continue
                p=Counts()
                p.size=sizeof(p)
                if not metric(h,byref(p),sizeof(p)):
                    if pid not in self.children():
                        continue
                    raise OSError("private byte counter")
                resident+=p.ws
                usage+=p.private
                members.append((pid,p.private//MB))
            finally:
                job.ok(job.close(h))
        state=Extended()
        job.ok(query(self.handle,EXTENDED,byref(state),sizeof(state),None))
        return (usage//MB,resident//MB,state.job_peak//MB,members)


START=("import subprocess,sys; "
       "sys.exit(118) if sys.stdin.buffer.read(1)!=b'L' else "
       "sys.exit(subprocess.call(sys.argv[1:],stdin=subprocess.DEVNULL,creationflags="
       "subprocess.CREATE_NO_WINDOW|subprocess.BELOW_NORMAL_PRIORITY_CLASS))")


def low_since(prior,commit,now):
    return None if commit>2048 else (prior if prior is not None else now)


def launch(args,work,log,counters,env,probe=False):
    # The only caller in the production path passes a validated PDS script.
    # The separate test exercises isolation and termination on tiny children.
    check(__name__=="__main__" if probe else not probe,"probe must be isolated")
    flags=subprocess.CREATE_NO_WINDOW|subprocess.BELOW_NORMAL_PRIORITY_CLASS
    task=Stage()
    worker=None
    start=time.monotonic()
    phys,commit,used,limit=system()
    cap=min(1536,max(1024,((phys-1800)//64)*64))
    journal=csv.writer(counters)
    journal.writerow(["elapsed","phys_mib","commit_mib","cap_mib","members","private_mib",
                      "rss_mib","job_peak_mib","other_used_delta_mib","limit_mib","pid_private_mib"])
    peak=largest_rss=other_peak=0
    remaining=commit
    last=changed=0
    low=None
    aborted=False
    try:
        worker=subprocess.Popen([sys.executable,"-B","-c",START,*args],cwd=work,env=env,
                                creationflags=flags,stdin=subprocess.PIPE,
                                stdout=log,stderr=subprocess.STDOUT)
        job.ok(job.assign(task.handle,int(worker._handle)))
        check(task.children()=={worker.pid},"worker was not enrolled")
        task.limit(cap)
        worker.stdin.write(b"L")
        worker.stdin.close()
        while True:
            now=time.monotonic()
            elapsed=now-start
            phys,free,consumed,limit=system()
            low=low_since(low,free,now)
            new=min(1536,next_cap(cap,phys,elapsed-changed))
            if new!=cap:
                cap=new
                changed=elapsed
            task.limit(cap)
            private,rss,peak,members=task.measurements()
            other=consumed-used-private
            other_peak=max(other_peak,other)
            largest_rss=max(largest_rss,rss)
            remaining=min(remaining,free)
            finished=worker.poll() is not None
            emergency=low is not None and now-low>=2.0
            abort_probe=probe and private>=24
            if elapsed>=last or finished or low is not None or abort_probe:
                journal.writerow([int(elapsed),phys,free,cap,len(members),private,rss,peak,other,
                                  limit," ".join(f"{a}/{b}" for a,b in sorted(members))])
                counters.flush()
                last=elapsed+2
            if emergency or abort_probe:
                aborted=True
                job.ok(stop(task.handle,117))
                worker.wait(15)
                break
            if finished:
                break
            if probe and elapsed>8:
                raise RuntimeError("test worker did not allocate")
            time.sleep(.25 if low is not None or probe else .5)
        for _ in range(100):
            if not task.children():
                break
            time.sleep(.05)
        check(not task.children(),"private job did not release all children")
        _,_,peak,_=task.measurements()
        return dict(status=worker.returncode,seconds=round(time.monotonic()-start,2),
                    peak_private_mib=peak,max_rss_mib=largest_rss,min_commit_mib=remaining,
                    other_peak_mib=other_peak,aborted=aborted)
    finally:
        if worker is not None and worker.stdin and not worker.stdin.closed:
            worker.stdin.close()
        job.ok(job.close(task.handle))
        if worker is not None and worker.poll() is None:
            worker.wait(timeout=15)


def test():
    check(low_since(None,2048,125)==125 and low_since(125,2048,128)==125
          and low_since(125,2049,128) is None,"threshold reset")
    before=job.limits(job.get_process())
    out=io.StringIO()
    result=launch([sys.executable,"-B","-c","import time; x=bytearray(40<<20);time.sleep(10)"],
                  Path(__file__).parent,subprocess.DEVNULL,out,os.environ,probe=True)
    check(result["aborted"] and result["status"]==117 and result["peak_private_mib"]>=24 and
          before==job.limits(job.get_process()),"isolated abort and accounting")
    print("PASS isolated worker, observer unchanged",result)


if __name__=="__main__":
    test()
