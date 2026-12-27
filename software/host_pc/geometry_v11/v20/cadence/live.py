"""Vector LIVE decode. Packet parsing, clocks and all STILL checks stay shared."""
import ctypes as ct
from functools import lru_cache
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from .. import link, wire_native as native

SOURCE=Path(__file__).with_suffix(".cpp")


def _paths():
    lib=native.TARGET/("live_"+native.digest(SOURCE)[:20]+".dll")
    return lib,lib.with_suffix(".sha256")


def build():
    """Only on explicit opt-in. Never build from a packet or in receive()."""
    native.build()
    path,tag=_paths()
    if not path.exists() and not tag.exists():
        compiler=Path(os.getenv("PG200_MINGW","D:/computer/mingw64/bin"))/"g++.exe"
        with TemporaryDirectory(dir=native.TARGET) as tmp:
            out=Path(tmp)/path.name
            subprocess.run([compiler,"-O3","-std=c++17","-Werror","-Wall","-Wextra","-static",
                 "-shared","-Wl,--no-insert-timestamp",SOURCE,"-o",out],
                timeout=120,check=True,creationflags=subprocess.CREATE_NO_WINDOW)
            if _paths()[0]!=path:
                raise RuntimeError("vector code changed")
            out.rename(path)
            with tag.open("x",encoding="ascii") as fp:
                fp.write(native.digest(path))
    _connect()
    return native.digest(path)


@lru_cache(maxsize=1)
def _connect():
    path,tag=_paths()
    if (path.resolve()!=path or tag.resolve()!=tag or not tag.is_file() or
            not path.is_file() or native.digest(path)!=tag.read_text("ascii").strip()):
        raise RuntimeError("build and verify the optional LIVE decoder first")
    lib=ct.CDLL(str(path))
    lib.hd_capable.argtypes=[]
    lib.hd_capable.restype=ct.c_int
    if lib.hd_capable()!=1:
        raise RuntimeError("SSSE3 required for vector LIVE mode")
    original=native.connect()
    lib.hd_live.argtypes=original.osh4_restore.argtypes
    lib.hd_live.restype=ct.c_int
    lib.hd_draw.argtypes=original.osh4_raster.argtypes
    lib.hd_draw.restype=ct.c_int
    return SimpleNamespace(osh4_restore=lib.hd_live,osh4_raster=lib.hd_draw,
                           osh4_span=original.osh4_span)


class VectorDuplex(link.Duplex):
    """One opt-in codec substitution after live frame CRC, no changes to STILL."""
    def __init__(self,binding):
        super().__init__(binding)
        self.live.lib=_connect()


class VectorRaster(native.Raster):
    def __init__(self):
        super().__init__()
        self.lib=_connect()

    def draw(self,frame):
        if self.palette.nbytes!=65536*4 or not self.palette.flags.c_contiguous:
            raise ValueError("palette")
        return super().draw(frame)
