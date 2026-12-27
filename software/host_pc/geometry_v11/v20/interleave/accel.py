"""Optional SSSE3 row validation for the same staged STILL decoder."""
import ctypes as ct
from functools import lru_cache
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from .. import wire as w,wire_native as native
from ..cadence import ingress,live
from .staged import StagedDuplex,_Prefix,_Still


SOURCE=Path(__file__).with_name("fold.cpp")


def names():
    dll=native.TARGET/("staged_"+native.digest(SOURCE)[:20]+".dll")
    return dll,dll.with_suffix(".sha256")


@lru_cache(maxsize=1)
def _loop():
    # Identical SSSE3 capability requirement to the LIVE codec.
    live._connect()
    path,tag=names()
    if (path.resolve()!=path or tag.resolve()!=tag or not path.is_file() or not tag.is_file()
            or native.digest(path)!=tag.read_text("ascii").strip()):
        raise RuntimeError("verify staged decoder before use")
    f=ct.CDLL(str(path)).hd_rows
    p,u=ct.c_void_p,ct.c_uint32
    f.argtypes=[p,u,p,u,ct.POINTER(u)]
    f.restype=ct.c_int
    return f


def build_accel():
    """Run on explicit request only, outside the receiving loop."""
    ingress.build()
    path,tag=names()
    if not path.exists() and not tag.exists():
        gcc=Path(os.getenv("PG200_MINGW","D:/computer/mingw64/bin"))/"g++.exe"
        with TemporaryDirectory(dir=native.TARGET) as tmp:
            out=Path(tmp)/path.name
            subprocess.run([gcc,"-std=c++17","-O3","-Wall","-Wextra","-Werror","-static",
                            "-shared","-Wl,--no-insert-timestamp",SOURCE,"-o",out],check=True,
                           timeout=100,creationflags=subprocess.CREATE_NO_WINDOW)
            if path!=names()[0]:
                raise RuntimeError("source_changed")
            out.rename(path)
            with tag.open("x",encoding="ascii") as fp:
                fp.write(native.digest(path))
    _loop()
    return native.digest(path)


class _Rows(_Prefix):
    def advance(self,source,rows):
        if not self.rows<rows<=w.HEIGHT:
            raise ValueError("staged_rows")
        n=(rows-self.rows)*w.WIDTH
        first=self.rows*w.WIDTH
        bpp=w.DTYPE.itemsize
        src=np.frombuffer(source,"u1",count=n*bpp,offset=first*bpp)
        counters=(ct.c_uint32*3)()
        if _loop()(src.ctypes.data,src.size,self.keep.ctypes.data+first,n,counters):
            raise RuntimeError("row_abi")
        self.illegal |= bool(counters[0])
        self.invalid+=counters[1]
        self.excluded+=counters[2]
        self.rows=rows


class _Packed(_Still):
    prefix_type=_Rows


class CompiledDuplex(StagedDuplex):
    """Exact same API and fallback as StagedDuplex, using verified SSSE3."""
    decoder_type=_Packed

    def __init__(self,profile):
        _loop()
        super().__init__(profile)
