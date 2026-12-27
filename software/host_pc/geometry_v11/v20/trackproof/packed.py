"""Optional Win64 single-scan extraction. Build off the frame path."""
import ctypes as ct
from functools import lru_cache
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from zlib import crc32
import numpy as np

from .. import wire as w, wire_native as cache
from . import contract


SOURCE = Path(__file__).with_name("read7.cpp").resolve()
LAYOUT = np.dtype([("raw_left","u1"),("raw_right","u1"),("left","u1"),("right","u1"),
                   ("disp_q","<u2"),("conf","u1")])


def names():
    binary = cache.TARGET/("read7_"+cache.digest(SOURCE)[:20]+".dll")
    return binary,binary.with_suffix(".sha256")


def build():
    """Explicit build only. No simulator or FPGA toolchain."""
    if os.name!="nt" or ct.sizeof(ct.c_void_p)!=8 or cache.TARGET.resolve()!=cache.TARGET:
        raise RuntimeError("local_win64_required")
    binary,tag = names()
    cache.TARGET.mkdir(parents=True, exist_ok=True)
    if not binary.exists() and not tag.exists():
        compiler = Path(os.getenv("PG200_MINGW","D:/computer/mingw64/bin"))/"g++.exe"
        with TemporaryDirectory(dir=cache.TARGET) as scratch:
            ipath = Path(scratch)/binary.name
            subprocess.run([compiler,"-std=c++17","-O3","-Wall","-Wextra","-Werror","-static",
                            "-shared","-Wl,--no-insert-timestamp",SOURCE,"-o",ipath],check=True)
            ipath.rename(binary)
            with tag.open("x",encoding="ascii") as fp:
                fp.write(cache.digest(binary))
    connect()


@lru_cache(maxsize=1)
def connect():
    binary,tag = names()
    if (binary.resolve()!=binary or tag.resolve()!=tag or not binary.is_file()
            or not tag.is_file() or cache.digest(binary)!=tag.read_text("ascii").strip()):
        raise RuntimeError("build_and_verify_read7")
    f = ct.CDLL(str(binary)).check_pairs
    p,u = ct.c_void_p,ct.c_uint32
    f.argtypes = [p,u,p,u,p,u,p,u,ct.POINTER(u),u]
    f.restype = ct.c_int
    return f


def split(pixels,mask):
    contract.need(type(pixels) is np.ndarray and pixels.dtype==LAYOUT and
                  pixels.flags.c_contiguous and pixels.shape==(720,1280) and
                  type(mask) is np.ndarray and mask.dtype==np.bool_ and
                  mask.shape==pixels.shape, "incompatible_packed_frame")
    keep = np.ascontiguousarray(mask)
    raw = np.empty(keep.size//2*5, dtype="u1")
    eyes = np.empty((2,*keep.shape), dtype="u1")
    out = (ct.c_uint32*4)()
    code = connect()(pixels.ctypes.data,pixels.nbytes,keep.ctypes.data,keep.size,
                     raw.ctypes.data,raw.nbytes,eyes.ctypes.data,eyes.nbytes,out,len(out))
    contract.need(code==0,"read7_layout")
    return raw,eyes,tuple(out)


def checked_eyes(frame,live_crc):
    """Only called after reopening immutable bytes and checking their CRC."""
    contract._planes(frame)
    contract.need(frame.full and w.DTYPE==LAYOUT,"history_only")
    raw,eyes,(illegal,missing,excluded,disagree) = split(frame.pixels,frame.trusted)
    contract.need(not illegal,"illegal_code")
    contract.need(not disagree and missing==frame.invalid and excluded==frame.excluded,
                  "confidence_or_count")
    contract.need(crc32(raw)==live_crc,"wrong_live_crc")
    return eyes
