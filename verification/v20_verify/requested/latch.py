"""Synthetic sender. Require actual online requests on a recorded sequence."""

import ctypes as ct
from hashlib import sha256
import os
from pathlib import Path
import subprocess, sys, tempfile
from time import perf_counter

HERE = Path(__file__).resolve().parent
VERIFY = HERE.parent
ROOT = VERIFY.parents[1]
sys.path[:0] = [str(VERIFY / "multi_chain"), str(VERIFY / "in_motion")]
from optical_source import ex, old, b, w, BATCH, Job, DIAG, require
from ledger import mr, np, digest, path, output, pulses, basis, frozen, save
from geometry_v11.v20.auto_pose.timeline import LAG, CLOSE
from geometry_v11.v20 import wire


class Latch(ct.Structure):
    _fields_ = [("request", ct.c_int32 * 3), ("grants", ct.c_int32), ("seen", ct.c_double * 3)]


assert ct.sizeof(Latch) == 40 and LAG >= 3 and CLOSE == 90


def recipe():
    require(
        digest(Path(ex.__file__))
        == "4f09fc3e1978861deee6959bd7c5607a1ce214ac3a2d208663e2fdc1b8986dd8",
        "review_updated_sender",
    )
    require(
        digest(ex.BASE / "wire_native.cpp")
        == "fb32f0d5e3cf142ba64fb2c53c4cace4b3da33bcdee5b8932107693812f56c1e",
        "review_updated_wire",
    )
    code = ex.recipe().decode()
    # A missing real request cancels the entire history suffix on a private
    # copy. The next period has no side data, so the concurrently prepared
    # next Slot is never modified.
    linkage = (HERE / "latch.hpp").read_text(encoding="ascii")
    for token, replacement in (
        (
            'extern "C" __declspec(dllexport) int pace(u64 sock,const Job* jobs,u32 n,',
            linkage + '\nextern "C" __declspec(dllexport) int pace(u64 sock,const Job* plan,u32 n,',
        ),
        ("Summary* summary,u32 gentle){", "Summary* summary,u32 gentle,RequestLatch* gate){"),
        (
            "    if(!jobs || !stats || !summary || n<1 || n>2500 || !loopback(s))return -1;",
            """    if(!plan || !gate || !stats || !summary || n<1 || n>2500 || !loopback(s))return -1;
    std::vector<Job> jobs(plan,plan+n);""",
        ),
        ("queue.post(jobs,0);", "queue.post(jobs.data(),0);"),
        (
            "        if(j.receipt){",
            """        if(j.receipt && j.receipt[4]==3){
            if(i+1>=n || jobs[i].count || jobs[i+1].count || jobs[i+1].receipt)return -9;
            if(!armed(gate,j.seq+1,now()/hz)){
                jobs[i].receipt=nullptr;
                for(u32 x=i+2;x<n;++x){
                    jobs[x].receipt=nullptr;
                    jobs[x].replay=nullptr;
                    jobs[x].count=0;
                }
            }
        }
        if(j.receipt){""",
        ),
    ):
        require(code.count(token) == 1, "cadence_abi")
        code = code.replace(token, replacement)
    return code.encode()


OUT = ROOT / ".sim_out/v20/latch"
BASE = ex.BASE


def build():
    require(OUT == OUT.resolve(), "redirected_output")
    OUT.mkdir(parents=True, exist_ok=True)
    code = recipe()
    wire = BASE / "wire_native.cpp"
    key = sha256(code + wire.read_bytes()).hexdigest()[:20]
    dll = OUT / ("request_" + key + ".dll")
    sig = dll.with_suffix(".sha256")
    if not dll.exists() and not sig.exists():
        gcc = Path(os.environ.get("PG200_MINGW", "D:/computer/mingw64/bin")) / "g++.exe"
        with tempfile.TemporaryDirectory(dir=OUT) as tmp:
            src = Path(tmp) / "latch.cpp"
            src.write_bytes(code)
            result = Path(tmp) / dll.name
            env = dict(os.environ, TEMP=tmp, TMP=tmp, TMPDIR=tmp)
            subprocess.run(
                [
                    gcc,
                    "-std=c++17",
                    "-O3",
                    "-static",
                    "-shared",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-Wl,--no-insert-timestamp",
                    "-I" + BASE.as_posix(),
                    src,
                    "-lws2_32",
                    "-o",
                    result,
                ],
                timeout=120,
                check=True,
                env=env,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            require(sha256(recipe() + wire.read_bytes()).hexdigest()[:20] == key, "recipe_changed")
            result.rename(dll)
            with sig.open("x", encoding="ascii") as fp:
                fp.write(digest(dll))
    require(
        dll == dll.resolve() and sig == sig.resolve() and digest(dll) == sig.read_text().strip(),
        "unverified_local_binary",
    )
    return dll


def bind(file):
    require(file == build(), "wrong_dll")
    dll = ct.CDLL(str(file))
    dll.authorize.argtypes = [ct.POINTER(Latch), ct.c_uint32, ct.c_uint32]
    dll.armed.argtypes = [ct.POINTER(Latch), ct.c_uint32, ct.c_double]
    dll.pace.argtypes = [
        ct.c_uint64,
        ct.POINTER(Job),
        ct.c_uint32,
        ct.POINTER(old.Span),
        ct.POINTER(old.Summary),
        ct.c_uint32,
        ct.POINTER(Latch),
    ]
    dll.materialize.argtypes = [ct.POINTER(Job), ct.c_void_p, ct.c_uint32]
    for f in (dll.authorize, dll.armed, dll.pace, dll.materialize):
        f.restype = ct.c_int
    return dll


def check():
    dll = bind(build())
    p = Latch()
    assert dll.armed(p, 97, 123.0) == 0 and p.grants == -1
    assert dll.authorize(p, 1, 97) == 1 and dll.armed(p, 97, 123.2) == 0
    q = Latch()
    assert dll.authorize(q, 1, 116) == 1 and dll.armed(q, 117, 1.2) == 0
    g = Latch()
    assert dll.authorize(g, 0, 3) == 0 and dll.authorize(g, 1, 0) == 0
    for i in range(1, 4):
        assert dll.authorize(g, i, i * 170) == 1
        assert dll.authorize(g, i, i * 170) == 0
        assert dll.armed(g, i * 170, 1.3 * i) == 1 and g.grants == i
    assert dll.armed(g, 710, 44.0) == 0
    print(
        "latched three online requests; expired, duplicate, absent, invalid and wrong sequences denied"
    )


if __name__ == "__main__":
    check()
