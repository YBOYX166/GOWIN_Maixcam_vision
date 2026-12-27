"""Strictly localhost, using only pre-existing synthetic optical receipts."""
from ctypes import (CDLL, Structure, POINTER, addressof, c_double, c_int, c_ubyte,
                    c_uint32, c_uint64, c_void_p)
from hashlib import sha256
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / ".sim_out/v20/cadence"
BASE = ROOT / "software/host_pc/geometry_v11/v20"
sys.path.insert(0, str(HERE.parent))
from fixture import TEST, np, pack, packets, w
import turn_link as upstream
from turn_link import compare, follow, require, digest

HOST = "127.0.0.1"
PERIOD = 3024.*750./94_400_000.
TIME_NAMES = ("expected", "first", "last", "done", "lag", "prepare", "wait", "send", "gap")


def memory():
    cmd = """$ErrorActionPreference='Stop'
if(Get-Process -Name pds_shell -ErrorAction SilentlyContinue){throw 'PDS busy'}
$os=Get-CimInstance Win32_OperatingSystem
if ($os.FreePhysicalMemory -le 2560KB -or $os.FreeVirtualMemory -le 5MB) {throw 'memory busy'}
Write-Output $os.FreePhysicalMemory"""
    return int(subprocess.check_output(["powershell.exe", "-NoProfile", "-Command", cmd],
                                       creationflags=subprocess.CREATE_NO_WINDOW).strip())


def build():
    require(OUT == OUT.resolve(), "redirected")
    OUT.mkdir(parents=True, exist_ok=True)
    src = HERE / "sender.cpp"
    key = sha256(src.read_bytes() + (BASE/"wire_native.cpp").read_bytes()).hexdigest()[:20]
    dll = OUT / ("pace_"+key+".dll")
    sig = dll.with_suffix(".sha256")
    if not dll.exists() and not sig.exists():
        gcc = Path(os.environ.get("PG200_MINGW", "D:/computer/mingw64/bin"))/"g++.exe"
        with tempfile.TemporaryDirectory(dir=OUT) as tmp:
            result = Path(tmp)/dll.name
            subprocess.run([gcc, "-std=c++17", "-O3", "-static", "-shared", "-Wall",
                "-Wextra", "-Werror", "-Wl,--no-insert-timestamp", "-I"+BASE.as_posix(),
                src, "-lws2_32", "-o", result], timeout=120, check=True,
                creationflags=subprocess.CREATE_NO_WINDOW)
            result.rename(dll)
            with sig.open("x", encoding="ascii") as fp:
                fp.write(digest(dll))
    require(dll == dll.resolve() and sig == sig.resolve() and digest(dll)==sig.read_text().strip(),
            "unverified local transmitter")
    return dll


class Job(Structure):
    _fields_=[("live",c_void_p), ("replay",c_void_p), ("count",c_uint32), ("seq",c_uint32)]


class Span(Structure):
    _fields_=[(k,c_double) for k in TIME_NAMES]


class Summary(Structure):
    _fields_=[(k,c_double) for k in ("frequency","start","stop","period","cpu")]+[
              (k,c_uint64) for k in ("count","sleeps","blocks")]


def address(buf):
    return addressof(c_ubyte.from_buffer(buf))


def expose(p):
    return bytearray(b"".join(packets(pack(p,False), dt=-104)))


def tick(seq):
    return (seq*27_000_000*3024*750 + 47_200_000)//94_400_000


class Source:
    def __init__(self, binary, initial, later, empty, periods, first=0, visits=3):
        self.dll=CDLL(str(binary))
        self.dll.pace.argtypes=[c_uint64,POINTER(Job),c_uint32,POINTER(Span),POINTER(Summary),c_uint32]
        self.dll.pace.restype=c_int
        require(visits in (1,3) and first in (0,3,6) and 250<=periods<=2500, "configuration")
        self.starts=[11+(periods-24)//3*i for i in range(visits)]
        require(self.starts[-1]+218 < periods-10, "insufficient time")
        src=[]
        self.inputs=[]
        self.periods=periods
        self.camera=None
        for j,start in enumerate(self.starts):
            k=first+j
            imgs, old, token=compare.read(initial,k)
            more, new=follow.read(later,k,initial)
            if self.camera is None:
                self.camera=old["cam"]
            require(old["cam"]==new["cam"]==self.camera and old["q6"]!=new["q6"]
                    and old["inputs"]!=new["inputs"], "reused input or unrelated camera")
            live, replay, after=[],bytearray(),[]
            self.inputs.append(dict(early=old["q6"],late=new["q6"],token=token))
            for i, (a,b) in enumerate(zip(imgs,more,strict=True)):
                live.append(expose(a))
                after.append(expose(b))
                replay.extend(b"".join(packets(pack(a,True),seq=start+i,dt=-104)))
            require(len(replay)==8*w.STILL*w.LENGTH, "still payload")
            src.append((live,replay,after))
            del imgs,more,a,b
        demo, info, _=compare.read(empty,12)
        require(info["cam"]==self.camera, "camera for empty")
        removed=expose(demo[0])
        self.inputs.append(dict(empty=info["q6"]))
        del demo
        self.keep=(src,removed)
        self.jobs=(Job*periods)()
        self.spans=(Span*periods)()
        self.crcs=[]
        choice=pos=0
        for i in range(periods):
            seq=i+1
            if choice+1<visits and seq==self.starts[choice+1]:
                require(pos==w.STILL*8, "overlapping replay")
                pos=0
                choice+=1
            dt=seq-self.starts[choice]
            live,replay,after=src[choice]
            buf=(removed if seq>periods-10 else live[dt] if 0<=dt<8 else after[(dt-8)%8])
            quota=192 if dt>=8 and pos<8*w.STILL else 0
            ptr=(address(replay)+pos*w.LENGTH) if quota else 0
            self.jobs[i]=Job(address(buf),ptr,quota,seq)
            pos+=quota
            cert_start=-(w.PAYLOAD+w.CRC.size+16)
            self.crcs.append(int.from_bytes(buf[cert_start:cert_start+4],"big"))
        require(pos==8*w.STILL and len(set(self.crcs))==16*visits+1, "template diversity")

    def launch(self, tx, gentle=True):
        summary=Summary()
        require(tx.getpeername()[0]==tx.getsockname()[0]==HOST, "only localhost")
        result=self.dll.pace(tx.fileno(), self.jobs, self.periods, self.spans, summary, int(gentle))
        require(result==0, "UDP source failed "+str(result))
        require(summary.count==self.periods*w.LIVE+len(self.starts)*8*w.STILL, "datagram count")
        return {k:getattr(summary,k) for k,_ in summary._fields_}


def sockets():
    sock=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
    tx=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET,socket.SO_RCVBUF,16*1024*1024)
        sock.bind((HOST,0))
        tx.bind((HOST,0))
        tx.connect(sock.getsockname())
        tx.setsockopt(socket.IPPROTO_UDP,2,w.LENGTH)
        return sock,tx
    except BaseException:
        sock.close()
        tx.close()
        raise
