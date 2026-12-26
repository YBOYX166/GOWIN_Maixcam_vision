"""Optional logical-processor restriction for a dedicated station launcher.

Pass a raw --worker-cores value (PowerShell -WorkerCores) to scope(). Launch
and reap the station's own children inside the context. Windows supplies the
initial inherited affinity. Only the calling process is read back here. No
PID lookup, child adjustment, PDH collection, process priority or saved policy.
"""
from contextlib import contextmanager
import os
import re
from threading import Lock


_ITEM = re.compile(r"(0|[1-9][0-9]?)(?:-(0|[1-9][0-9]?))?")
_ACTIVE = Lock()  # Process affinity is shared by all threads.


def parse(spec):
    """Return sorted zero-based logical CPU IDs in one Windows group."""
    if type(spec) is not str or not 1 <= len(spec) <= 191:
        raise ValueError("worker_cores_syntax")
    ids = set()
    for item in spec.split(","):
        m = _ITEM.fullmatch(item)
        if not m:
            raise ValueError("worker_cores_syntax")
        first = int(m[1])
        last = int(m[2]) if m[2] is not None else first
        if last >= 64 or (m[2] is not None and last <= first):
            raise ValueError("worker_cores_range")
        for index in range(first, last+1):
            if index in ids:
                raise ValueError("worker_cores_duplicate")
            ids.add(index)
    return tuple(sorted(ids))


def _ids(mask):
    return [i for i in range(mask.bit_length()) if mask & (1 << i)]


class _Current:
    """Windows pseudo-handle for self only. No externally supplied handles."""
    def __init__(self):
        if os.name != "nt":
            raise RuntimeError("worker_cores_windows_required")
        import ctypes as ct
        self.ct = ct
        self.process = ct.c_void_p(-1)
        self.api = ct.WinDLL("kernel32", use_last_error=True)
        self.api.GetActiveProcessorGroupCount.argtypes = []
        self.api.GetActiveProcessorGroupCount.restype = ct.c_uint16
        ptr = ct.POINTER(ct.c_size_t)
        self.api.GetProcessAffinityMask.argtypes = [ct.c_void_p, ptr, ptr]
        self.api.GetProcessAffinityMask.restype = ct.c_int
        self.api.SetProcessAffinityMask.argtypes = [ct.c_void_p, ct.c_size_t]
        self.api.SetProcessAffinityMask.restype = ct.c_int

    def read(self):
        if self.api.GetActiveProcessorGroupCount() != 1:
            raise RuntimeError("worker_cores_single_group_required")
        ct = self.ct
        before, system = ct.c_size_t(), ct.c_size_t()
        if not self.api.GetProcessAffinityMask(self.process, ct.byref(before), ct.byref(system)):
            raise ct.WinError(ct.get_last_error())
        return before.value, system.value

    def write(self, mask):
        if not self.api.SetProcessAffinityMask(self.process, mask):
            raise self.ct.WinError(self.ct.get_last_error())


@contextmanager
def scope(spec=None):
    """Yield None by default, else a JSON record finalized on context exit."""
    if spec is None:
        yield None
        return
    ids = parse(spec)
    desired = sum(1 << n for n in ids)
    if not _ACTIVE.acquire(blocking=False):
        raise RuntimeError("worker_cores_scope_busy")
    try:
        api = _Current()
        previous, system = api.read()
        if not 0 < previous <= system < 1 << 64 or previous & ~system:
            raise RuntimeError("worker_cores_bad_mask")
        if desired & ~previous:
            raise ValueError("worker_cores_not_allowed")
        changed = desired != previous
        report = dict(schema="station-worker-cores-v1", group=0, scope="current_process",
                      requested=list(ids), previous=_ids(previous), system=_ids(system),
                      changed=changed, children_verified=False, restored=None)
        try:
            if changed:
                try:
                    api.write(desired)
                except OSError:
                    # Failed SetProcessAffinityMask leaves the original mask intact.
                    changed = False
                    raise
            actual, active = api.read()
            if actual != desired or active != system:
                raise RuntimeError("worker_cores_readback")
            report["effective"] = _ids(actual)
            yield report
        finally:
            if changed:
                try:
                    api.write(previous)
                except OSError as exc:
                    report["restored"] = False
                    raise RuntimeError("worker_cores_restore_failed") from exc
            if changed or desired == previous:
                report["restored"] = False
                if api.read() != (previous, system):
                    raise RuntimeError("worker_cores_restore_readback")
                report["restored"] = True
    finally:
        _ACTIVE.release()


def recommend(data, begin, end, *, allowed, count):
    """Suggest one A/B candidate from existing PDH rows, never apply it.

    The caller supplies both eligible IDs and desired width. Prefer cores
    ranking well on both time busy and DPC+ISR without adding interrupt time
    to busy time again. Tied choices at the boundary do not justify a cut.
    """
    if __package__:
        from . import core_load
    else:
        import core_load

    ids = parse(allowed)
    if type(count) is not int or not 1 <= count < len(ids):
        raise ValueError("worker_cores_width")
    sample = core_load.inside(data, begin, end)
    if (sample["status"] != "ok" or end-begin < 10. or sample["coverage_pct"] < 95.
            or sample["valid"] < 32 or sample["invalid_reasons"].get("changed_processors")):
        raise ValueError("worker_cores_insufficient_coverage")
    rows = sample["cores"]
    if any(not name.startswith("0,") or int(name[2:]) >= 64 for name in rows):
        raise ValueError("worker_cores_single_group_required")
    if any(f"0,{i}" not in rows for i in ids):
        raise ValueError("worker_cores_missing_processors")
    readings = []
    for i in ids:
        row = rows[f"0,{i}"]
        readings.append((row["busy_pct"], row["dpc_pct"]+row["isr_pct"]))
    table = []
    for i, (busy, irq) in zip(ids, readings, strict=True):
        occupied = sum(b < busy for b, _ in readings)
        interrupts = sum(d < irq for _, d in readings)
        table.append(dict(cpu=i, busy_pct=busy, dpc_isr_pct=irq,
                          rank=[max(occupied, interrupts), occupied+interrupts]))
    table.sort(key=lambda row: row["rank"])
    if table[count-1]["rank"] == table[count]["rank"]:
        raise ValueError("worker_cores_ambiguous")
    return dict(schema="station-worker-advice-v1", applied=False,
                candidate=",".join(map(str, sorted(x["cpu"] for x in table[:count]))),
                valid=sample["valid"], coverage_pct=sample["coverage_pct"], ranked=table)
