"""Bounded CPU reference for the wide branch. No auto-builds or video writes."""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import ctypes as ct
import json
import os
import shutil
import subprocess
import sys

import numpy as np
if __package__:
    from . import opposite
else:
    import opposite


SOURCE = Path(__file__).resolve().with_name("wide_kernel.cpp")
CACHE = SOURCE.parents[3]/".sim_out"/"v20"/"wide_cpu"
DIGEST = "d2cef456e346fb747f7fa85b3200531ec712e84ebaa769592c4aa845a85cc616"


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def paths():
    dll = CACHE/("wide_"+digest(SOURCE)[:24]+".dll")
    return dll, dll.with_suffix(".sha256")


def build():
    need(os.name == "nt" and ct.sizeof(ct.c_void_p) == 8 and CACHE.resolve() == CACHE
         and shutil.disk_usage(SOURCE.parent).free >= 3*1024**3, "win64_and_free_space")
    CACHE.mkdir(exist_ok=True, parents=True)
    dll, seal = paths()
    if not dll.exists() and not seal.exists():
        compiler = Path(os.getenv("PG200_MINGW", "D:/computer/mingw64/bin"))/"g++.exe"
        with TemporaryDirectory(dir=CACHE) as tmp:
            path = Path(tmp)/dll.name
            subprocess.run([compiler, "-O3", "-std=c++17", "-Wall", "-Wextra", "-Werror",
                            "-static", "-shared", "-Wl,--no-insert-timestamp", SOURCE,
                            "-o", path], check=True, timeout=90, creationflags=subprocess.CREATE_NO_WINDOW)
            need(paths() == (dll,seal) and 0 < path.stat().st_size < 4*1024**2, "unexpected_dll")
            path.rename(dll)
            with seal.open("x",encoding="ascii") as f:
                f.write(digest(dll)+"\n")
    connect()
    return dict(bytes=dll.stat().st_size, binary=digest(dll), source=digest(SOURCE))


@lru_cache(maxsize=1)
def connect():
    dll, seal = paths()
    need(dll.resolve() == dll and dll.is_file() and seal.resolve() == seal and seal.is_file()
         and digest(dll) == seal.read_text(encoding="ascii").strip(), "build_first")
    fn = ct.CDLL(str(dll)).pg200_wide
    p, i = ct.c_void_p, ct.c_int
    fn.argtypes = [p,p,i,i,p,p,i,p]
    fn.restype = i
    return fn


def wide(q, valid, x, y):
    x, y = opposite.checked(q, valid, x, y)
    height, width = q.shape
    need(0 < min(height,width) and max(height,width,len(x)) < 2**31, "dimensions")
    q, valid, x, y = [np.require(a, requirements=["C","A"]) for a in (q,valid,x,y)]
    result = np.empty(len(x),dtype=np.uint16)
    need(connect()(q.ctypes.data,valid.ctypes.data,width,height,x.ctypes.data,
                   y.ctypes.data,len(x),result.ctypes.data) == 0, "cpu_contract")
    return result


def sample(q, valid, x, y, dc):
    answer = wide(q,valid,x,y)
    ok = (answer > max(0.,dc*64.)) & (answer < 6144) & (answer <= (x.astype(np.int64)-5)*64)
    return np.where(ok,answer,q[y,x])


def frozen():
    """Independent CPU equivalence on previously sealed sparse addresses."""
    import predict_votes as p
    connect()
    meta = p.verified("01", DIGEST)
    result = dict(scope="synthetic_A_live_sparse", authority=False, physical=False,
                  grid=DIGEST, binary=digest(paths()[0]), source=digest(SOURCE))
    n = changed = 0
    times = []
    for index, _, _, frame, cam, _, codes, x, y in p.data_rows("01",meta):
        # Timings include mask construction and strided DTYPE conversion.
        a = perf_counter()
        q, dc = frame["disp_q"], cam["d_cx"]
        valid = p.wire.reliable(q, frame["conf"] & p.wire.CONF_LIVE)
        valid &= q > 64.*dc
        valid &= q <= 64*(np.arange(q.shape[1], dtype=np.int32)-5)
        b = perf_counter()
        answer = sample(q,valid,x,y,dc)
        c = perf_counter()
        need(len(times) == index and np.array_equal(answer,codes["wide"]), "different_q6")
        times.append(((b-a)*1e3,(c-b)*1e3,(c-a)*1e3))
        n += len(answer)
        changed += int(np.count_nonzero(answer != codes["native"]))
        del q, valid, frame
    need(n == meta["sites"] == 187883 and len(times)==63 and p.verified("01",DIGEST)==meta,
         "incomplete")
    return dict(**result, frames=len(times), queries=n, changed=changed, errors=0,
                ms=["mask","cpu_query","together"],
                p50_p95_max=np.percentile(times,[50,95,100],axis=0).round(5).tolist(),
                peak_mib=p.budget())


if __name__ == "__main__":
    op, = sys.argv[1:]
    print(json.dumps({"--build":build,"--check":frozen}[op](),sort_keys=True))
