"""Bound resident pages of this one runner's child processes on Windows.

Launch only in the dedicated command-line process. The anonymous job confines
the PID query to our private build. No global settings or other jobs change.
"""
from ctypes import (WinDLL, POINTER, Structure, byref, c_size_t, c_void_p,
                    get_last_error, WinError, sizeof)
from ctypes.wintypes import BOOL, DWORD, HANDLE
import os
import subprocess
import sys
import time

MIB=1024*1024
BASIC_PROCESS_ID_LIST=3
SET_QUOTA_AND_QUERY=0x0100|0x0400
HARD_MAX_SOFT_MIN=4|2


class Children(Structure):
    _fields_=[("all",DWORD),("used",DWORD),("pids",c_size_t*128)]


def api(name,result,*types):
    func=getattr(WinDLL("kernel32",use_last_error=True),name)
    func.argtypes=types
    func.restype=result
    return func


def ok(rc):
    if not rc:
        raise WinError(get_last_error())
    return rc


get_process=api("GetCurrentProcess",HANDLE)
create_job=api("CreateJobObjectW",HANDLE,c_void_p,c_void_p)
assign=api("AssignProcessToJobObject",BOOL,HANDLE,HANDLE)
job_list=api("QueryInformationJobObject",BOOL,HANDLE,DWORD,POINTER(Children),DWORD,c_void_p)
read_ws=api("GetProcessWorkingSetSizeEx",BOOL,HANDLE,POINTER(c_size_t),POINTER(c_size_t),POINTER(DWORD))
set_ws=api("SetProcessWorkingSetSizeEx",BOOL,HANDLE,c_size_t,c_size_t,DWORD)
is_member=api("IsProcessInJob",BOOL,HANDLE,HANDLE,POINTER(BOOL))
open_process=api("OpenProcess",HANDLE,DWORD,BOOL,DWORD)
close=api("CloseHandle",BOOL,HANDLE)


def limits(handle):
    low,high,flags=c_size_t(),c_size_t(),DWORD()
    ok(read_ws(handle,byref(low),byref(high),byref(flags)))
    return low.value, high.value, flags.value


class Runner:
    def __init__(self):
        # No process external to this script is assigned. Do not set a
        # guaranteed minimum, global quota, affinity or a commit limit.
        self.handle=ok(create_job(None,None))
        ok(assign(self.handle,get_process()))
        self.owner=os.getpid()
        if self.children():
            raise RuntimeError("unexpected members in a fresh job")

    def children(self):
        tree=Children()
        ok(job_list(self.handle,BASIC_PROCESS_ID_LIST,byref(tree),sizeof(tree),None))
        ids=set(tree.pids[:tree.used])
        if self.owner not in ids or tree.all!=tree.used:
            raise RuntimeError("incomplete private job membership")
        return ids-{self.owner}

    def limit(self,cap):
        if type(cap) is not int or not 64<=cap<=4096:
            raise ValueError("unsupported working-set target")
        count=0
        for pid in self.children():
            process=open_process(SET_QUOTA_AND_QUERY,False,pid)
            if not process:
                err=get_last_error()
                if pid not in self.children():
                    continue
                raise WinError(err)
            try:
                # Membership is rechecked against the *open handle* to
                # protect against PID reuse between enumeration and open.
                member=BOOL()
                ok(is_member(process,self.handle,byref(member)))
                if not member.value:
                    continue
                low,high,flags=limits(process)
                if not flags&4 or high!=cap*MIB:
                    ok(set_ws(process,low,cap*MIB,HARD_MAX_SOFT_MIN))
                    _,high,flags=limits(process)
                    if not flags&4 or high!=cap*MIB:
                        raise RuntimeError("working set not bounded")
                count+=1
            except OSError:
                if pid in self.children():
                    raise
            finally:
                close(process)
        return count


def test():
    job=Runner()
    before=limits(get_process())
    child=[sys.executable,"-B",os.path.abspath(__file__),"--child"]
    for depth in ("","--grandchild"):
        with subprocess.Popen(child+([depth] if depth else []),stdout=subprocess.PIPE,
                              creationflags=subprocess.CREATE_NO_WINDOW) as p:
            observations=[]
            while p.poll() is None:
                observations.append(job.limit(128))
                time.sleep(.05)
            output=p.stdout.read().strip()
            if p.returncode or output!=b"seen" or max(observations,default=0)<1+bool(depth):
                raise AssertionError(("job did not cover the expected process tree",
                                      depth,p.returncode,output,max(observations,default=0)))
    for _ in range(25):
        if not job.children():
            break
        time.sleep(.05)
    if job.children() or before!=limits(get_process()):
        raise AssertionError(("runner was affected",len(job.children()),before,limits(get_process())))
    print("PASS private children and grandchildren bounded at 128 MiB. Runner unchanged.")


if __name__=="__main__":
    if sys.argv[1:]==["--child","--grandchild"]:
        raise SystemExit(subprocess.call([sys.executable,"-B",os.path.abspath(__file__),"--child"],
                                         stdout=sys.stdout,creationflags=subprocess.CREATE_NO_WINDOW))
    elif sys.argv[1:]==["--child"]:
        for _ in range(100):
            _,high,flags=limits(get_process())
            if flags&4 and high==128*MIB:
                print("seen")
                break
            time.sleep(.05)
        else:
            raise SystemExit("no cap")
    elif len(sys.argv)==1:
        test()
    else:
        raise SystemExit("Run without arguments for a private Windows Job test.")
