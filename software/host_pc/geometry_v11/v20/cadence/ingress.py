"""Single-owner IOCP, opt-in 128-packet wakeups and stable LIVE/STILL split."""
import ctypes as ct
from functools import lru_cache
from hashlib import sha256
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from ... import queued_reader as queue
from .. import wire_native as native
from . import live


def recipe():
    # Reuse the upstream queue implementation. Only the wake hint, copyout
    # threshold and dispatch helper differ; producer timestamps stay intact.
    body=queue.recipe("iocp")
    guard=b"if(!(h[28]&1u) || h[29]!=6)return false;"
    for src,dst in (
        (guard,b'if(p.size==1348 && (h[44]&1u) && h[45]==6 && h[47]==1 && '
               b'!std::memcmp(h,"OSH4",4))return true;\n    '+guard),
        (b"((out^before)&~31u)",b"((out^before)&~127u)"),
        (b"-tail<32)WaitForSingleObject",b"-tail<128)WaitForSingleObject")):
        if body.count(src)!=1:
            raise RuntimeError("review new IOCP ABI before enabling batching")
        body=body.replace(src,dst)
    return body+b"\n"+Path(__file__).with_suffix(".cpp").read_bytes()


def _paths():
    source=recipe()
    path=native.TARGET/("hd_queue_"+sha256(source).hexdigest()[:20]+".dll")
    return source,path,path.with_suffix(".sha256")


def build():
    if not queue.names("iocp")[2].is_file():
        queue.build("iocp")
    live.build()
    body,path,tag=_paths()
    if not path.exists() and not tag.exists():
        cc=Path(os.getenv("PG200_MINGW","D:/computer/mingw64/bin"))/"g++.exe"
        with TemporaryDirectory(dir=native.TARGET) as tmp:
            src=Path(tmp)/"hd_queue.cpp"
            out=Path(tmp)/path.name
            src.write_bytes(body)
            subprocess.run([cc,"-std=c++17","-O3","-static","-shared","-Werror","-Wall",
                            "-Wextra","-Wl,--no-insert-timestamp",src,"-lws2_32","-o",out],
                           timeout=120,check=True,creationflags=subprocess.CREATE_NO_WINDOW)
            if _paths()[1]!=path:
                raise RuntimeError("queue source changed")
            out.rename(path)
            with tag.open("x",encoding="ascii") as fp:
                fp.write(native.digest(path))
    library()
    return native.digest(path)


@lru_cache(maxsize=1)
def library():
    _,path,tag=_paths()
    if (path.resolve()!=path or tag.resolve()!=tag or not path.is_file() or not tag.is_file()
            or native.digest(path)!=tag.read_text("ascii").strip()):
        raise RuntimeError("build batched IOCP first")
    base=queue.library("iocp")
    dll=ct.CDLL(str(path))
    for name in ("queue_open","queue_close","queue_take"):
        dst,src=getattr(dll,name),getattr(base,name)
        dst.argtypes,dst.restype=src.argtypes,src.restype
    dll.hd_partition.argtypes=[ct.c_void_p,ct.c_uint32,ct.c_void_p]
    dll.hd_partition.restype=ct.c_int
    return dll


class BatchedDuplex(live.VectorDuplex):
    """Keep packet order per verifier. Never swap two possible publications."""
    def __init__(self,profile):
        super().__init__(profile)
        self._tmp=native.Buffer()
        self._split=library().hd_partition
        self.mixed=self.ordered=0

    def batch(self,buf,n):
        if type(buf) is not native.Buffer or type(n) is not int or not 0<=n<=native.BATCH:
            raise ValueError("io_buffer")
        if not n:
            return []
        split=self._split(buf,n,self._tmp)
        if not 0<=split<=n:
            raise RuntimeError("partition_abi")
        if not split:
            return self.still.batch(buf,n)
        if split==n:
            return self.live.batch(buf,n)
        self.mixed+=1
        # Either stream can finish via an out-of-order final datagram, not
        # necessarily the packet with the terminal flag. Use remaining counts.
        if (self.live.active is not None and self.live.left<=split
            and self.still.active is not None and self.still.left<=n-split):
            self.ordered+=1
            return super().batch(buf,n)
        frames=self.live.batch(self._tmp,split)
        frames.extend(self.still.batch(self._tmp,n,split))
        return frames
