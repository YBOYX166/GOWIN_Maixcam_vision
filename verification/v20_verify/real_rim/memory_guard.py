"""Keep the offline development drivers single-threaded and memory-limited."""
import ctypes as C
import os

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"


MiB = 1024**2
LIMIT = 350*MiB


def free():
    # Use system commit headroom, not the private job's remaining quota.
    data = (C.c_ulonglong * 13)()
    if not kernel.K32GetPerformanceInfo(data, C.sizeof(data)):
        raise C.WinError(C.get_last_error())
    if data[5]*data[10] <= 2.4*1024**3 or (data[2]-data[1])*data[10] <= 7*1024**3:
        raise SystemExit("postpone_low_ram")


def peak():
    # PROCESS_MEMORY_COUNTERS on Win64, including peak resident set.
    data = (C.c_ulonglong * 9)()
    data[0] = C.sizeof(data)
    if not kernel.K32GetProcessMemoryInfo(this, data, C.sizeof(data)):
        raise C.WinError(C.get_last_error())
    if max(data[1], data[8]) > LIMIT:
        raise MemoryError("memory_budget")
    return dict(working_mib=round(data[1]/MiB, 2), commit_mib=round(data[8]/MiB, 2))


class _Job(C.Structure):
    _fields_ = [("user", C.c_int64), ("job", C.c_int64), ("flags", C.c_uint32),
                ("minimum", C.c_size_t), ("maximum", C.c_size_t), ("count", C.c_uint32),
                ("affinity", C.c_size_t), ("priority", C.c_uint32), ("scheduling", C.c_uint32),
                ("io", C.c_uint64 * 6), ("process_limit", C.c_size_t),
                ("job_limit", C.c_size_t), ("peak_process", C.c_size_t), ("peak_job", C.c_size_t)]


def restrict():
    global kernel, this, job
    if os.name != "nt" or C.sizeof(C.c_void_p) != 8 or C.sizeof(_Job) != 144:
        raise SystemExit("Win64_required")
    kernel = C.WinDLL("kernel32", use_last_error=True)
    free()
    kernel.GetCurrentProcess.restype = kernel.CreateJobObjectW.restype = C.c_void_p
    this = C.c_void_p(kernel.GetCurrentProcess())
    job = C.c_void_p(kernel.CreateJobObjectW(None, None))
    # JOB_OBJECT_LIMIT_PROCESS_MEMORY, class JobObjectExtendedLimitInformation.
    info = _Job(flags=0x100, process_limit=LIMIT)
    if (not job or not kernel.SetInformationJobObject(job, 9, C.byref(info), C.sizeof(info))
            or not kernel.AssignProcessToJobObject(job, this)):
        raise C.WinError(C.get_last_error())
    peak()
