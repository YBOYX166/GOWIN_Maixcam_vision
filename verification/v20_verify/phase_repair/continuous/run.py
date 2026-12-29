"""Single-process-at-a-time, opt-in MODE2 full-raster simulation on Windows."""
import ctypes as ct
from ctypes import wintypes as wt
import os
from pathlib import Path
import subprocess
import tempfile
from time import monotonic

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
RTL = ROOT / "hardware/fpga_sys"
OUT = ROOT / ".sim_out/v20/phase_repair/continuous"
SUITE = Path(os.environ.get("OSS_CAD_SUITE", "D:/cerc01/oss-cad-suite"))
GCC = Path(os.environ.get("MINGW_BIN", "D:/computer/mingw64/bin"))
INC = SUITE / "share/verilator/include"
TOP = "phase_continuous"
MIB = 1024 * 1024
CAP = 384 * MIB


class Basic(ct.Structure):
    _fields_ = [("user", ct.c_int64), ("job", ct.c_int64), ("flags", wt.DWORD),
                ("low", ct.c_size_t), ("high", ct.c_size_t), ("active", wt.DWORD),
                ("mask", ct.c_size_t), ("priority", wt.DWORD), ("schedule", wt.DWORD)]


class Limits(ct.Structure):
    _fields_ = [("basic", Basic), ("io", ct.c_uint64 * 6),
                ("process", ct.c_size_t), ("job", ct.c_size_t),
                ("peak_process", ct.c_size_t), ("peak_job", ct.c_size_t)]


def budget():
    # Dedicated anonymous job holds just this Python process and descendants.
    # Aggregate committed-memory limit, not an estimate from periodic polling.
    api = ct.WinDLL("kernel32", use_last_error=True)

    def call(name, restype, argtypes, *args):
        fn = getattr(api, name)
        fn.argtypes, fn.restype = argtypes, restype
        result = fn(*args)
        if not result:
            raise ct.WinError(ct.get_last_error())
        return result

    handle = call("CreateJobObjectW", wt.HANDLE, [ct.c_void_p, wt.LPCWSTR], None, None)
    info = Limits()
    info.basic.flags = 0x200  # JOB_OBJECT_LIMIT_JOB_MEMORY
    info.job = CAP
    props = [wt.HANDLE, ct.c_int, ct.c_void_p, wt.DWORD]
    call("SetInformationJobObject", wt.BOOL, props, handle, 9, ct.byref(info), ct.sizeof(info))
    current = call("GetCurrentProcess", wt.HANDLE, [])
    call("SetPriorityClass", wt.BOOL, [wt.HANDLE, wt.DWORD], current,
         subprocess.BELOW_NORMAL_PRIORITY_CLASS)
    call("AssignProcessToJobObject", wt.BOOL, [wt.HANDLE, wt.HANDLE], handle, current)

    def peak():
        result = Limits()
        call("QueryInformationJobObject", wt.BOOL, [*props, ct.c_void_p],
             handle, 9, ct.byref(result), ct.sizeof(result), None)
        if result.job != CAP or not result.basic.flags & 0x200 or result.peak_job >= 450*MIB:
            raise SystemExit("Job memory limit mismatch")
        return result.peak_job / MIB
    peak()
    return peak


def main():
    if os.name != "nt":
        raise SystemExit("This bounded driver requires a Windows Job Object")
    if OUT.resolve() != OUT:
        raise SystemExit("Unexpected output alias")
    peak = budget()
    start = monotonic()
    OUT.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="trial_", dir=OUT))
    env = dict(os.environ, TMP=str(work), TEMP=str(work), TMPDIR=str(work),
               VERILATOR_ROOT=INC.parent.as_posix(), OMP_NUM_THREADS="1",
               PATH=os.pathsep.join(map(str, (GCC, SUITE/"bin", SUITE/"lib", os.environ["PATH"]))))

    def run(*command, timeout=70):
        result = subprocess.run([str(x) for x in command], env=env, cwd=work, timeout=timeout,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, errors="replace",
                                creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS |
                                subprocess.CREATE_NO_WINDOW)
        if result.returncode:
            (work / "error.log").write_text(result.stdout, encoding="utf-8")
            print(result.stdout[-1200:].replace(str(ROOT), ".").replace(str(SUITE), "<suite>"))
            raise SystemExit(f"{Path(command[0]).name} failed, peak {peak():.1f} MiB")
        return result.stdout

    sources = [RTL / name for name in ("hd_sensor_v20.v", "hd_phase_v20.v", "pair_timestamp_v6.v",
                                        "hd_dvp_rows_v20.v", "hd_ingress_v20.v")]
    run(SUITE/"bin/verilator_bin.exe", "--cc", "--top-module", TOP, "--threads", "1",
        "--output-split", "6000", "-Wno-WIDTH", "-Wno-PINMISSING",
        "--Mdir", work.as_posix(), HERE/(TOP+".sv"), *sources)
    cpp = sorted(work.glob("V*.cpp"))
    if not cpp:
        raise SystemExit("No generated model")
    print("Compiling sequentially, job limit 384 MiB", flush=True)
    compiler = GCC / "g++.exe"
    objects = []
    for source in [INC/"verilated.cpp", INC/"verilated_threads.cpp", *cpp, HERE/"drive.cpp"]:
        obj = work / (source.stem + ".o")
        level = "-O0" if source.parent == INC else "-O2"
        run(compiler, "-std=c++17", level, "-g0", "-Wno-attributes", "-DNDEBUG",
            "--param=ggc-min-expand=8", "--param=ggc-min-heapsize=8192",
            "-I.", "-I"+INC.as_posix(), "-I"+(INC/"vltstd").as_posix(), "-c", source, "-o", obj)
        objects.append(obj)
    exe = work / "phase_compare.exe"
    run(compiler, *objects, "-o", exe, "-lpsapi")
    print(f"Running strict and repair together, build peak {peak():.1f} MiB", flush=True)
    before = monotonic()
    result = run(exe, timeout=145)
    if not all(result.count(marker) == 1 for marker in ("STRICT ", "REPAIR ", "PASS full_frames=")):
        raise SystemExit("Missing comparison")
    print(result.strip())
    print(f"PASS job_peak_commit_mib={peak():.1f} simulation_s={monotonic()-before:.2f} "
          f"total_s={monotonic()-start:.2f}")


if __name__ == "__main__":
    main()
