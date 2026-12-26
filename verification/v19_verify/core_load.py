"""Read-only Windows PDH timing for the whole machine, without process details.

Instances identify logical processors, not physical cores or an interrupt source.
Never adjust placement, priority, drivers or network settings. Only intervals
with valid samples at both ends may contribute to an aggregate.
"""
from collections import Counter
import ctypes as c
import math
import os
import re
from threading import Event, Thread
from time import perf_counter

SCHEMA = "pdh-core-v1"
PERIOD = .25
_NS100 = 10_000_000
_MAX = (1 << 63) - 1
_NAMES = re.compile(r"(?:0|[1-9][0-9]*),(?:0|[1-9][0-9]*)")
_TYPES = (("% Processor Time", 0x21510500), ("% DPC Time", 0x20510500),
          ("% Interrupt Time", 0x20510500))
_MORE = 0x800007d2
_U32, _HANDLE = c.c_uint32, c.c_void_p


class _Raw(c.Structure):
    _fields_ = [("status", _U32), ("timestamp", _U32*2),
                ("first", c.c_int64), ("second", c.c_int64), ("multi", _U32)]


class _Item(c.Structure):
    _fields_ = [("name", c.c_wchar_p), ("value", _Raw)]


def _check(ok, reason):
    if not ok:
        raise ValueError(reason)


class _Query:
    def __init__(self):
        _check(os.name == "nt", "unsupported")
        dll = c.WinDLL("pdh.dll")

        def function(name, *args):
            f = getattr(dll, name)
            f.argtypes, f.restype = args, _U32
            return f

        pointer = c.POINTER(_U32)
        start = function("PdhOpenQueryW", c.c_wchar_p, c.c_size_t, c.POINTER(_HANDLE))
        add = function("PdhAddEnglishCounterW", _HANDLE, c.c_wchar_p, c.c_size_t, c.POINTER(_HANDLE))
        info = function("PdhGetCounterInfoW", _HANDLE, c.c_int, pointer, c.c_void_p)
        self.collect = function("PdhCollectQueryData", _HANDLE)
        self.values = function("PdhGetRawCounterArrayW", _HANDLE, pointer, pointer, c.c_void_p)
        self.close = function("PdhCloseQuery", _HANDLE)
        self.query, self.handles = _HANDLE(), []
        _check(start(None, 0, c.byref(self.query)) == 0, "query_open")
        try:
            for text, kind in _TYPES:
                counter = _HANDLE()
                path = "\\Processor Information(*)\\" + text
                _check(add(self.query, path, 0, c.byref(counter)) == 0, "counter_missing")
                # PDH_COUNTER_INFO_W starts with dwLength, dwType. Refuse a
                # different time base, especially a non-inverse first timer.
                n = _U32()
                _check(info(counter, 0, c.byref(n), None) == _MORE and 8 <= n.value <= 2**20,
                       "type_size")
                record = c.create_string_buffer(n.value)
                _check(info(counter, 0, c.byref(n), record) == 0 and
                       _U32.from_buffer(record, 4).value == kind, "timer_type")
                self.handles.append(counter)
        except BaseException:
            self.close(self.query)
            raise

    def _array(self, handle):
        n, count = _U32(), _U32()
        call = self.values
        _check(call(handle, c.byref(n), c.byref(count), None) == _MORE and
               c.sizeof(_Item) <= n.value <= 2**22, "array_size")
        buf = c.create_string_buffer(n.value)
        _check(call(handle, c.byref(n), c.byref(count), buf) == 0 and
               0 < count.value * c.sizeof(_Item) <= len(buf), "array_read")
        result = {}
        for item in (_Item * count.value).from_buffer(buf):
            name, v = item.name, item.value
            if name and re.fullmatch(r"(?:[0-9]+,)?_Total", name):
                continue
            _check(name and _NAMES.fullmatch(name) and name not in result, "instance")
            _check(v.status in (0, 1) and v.first >= 0 and v.second > 0, "counter_status")
            result[name] = (v.second, v.first)
        _check(result, "no_processors")
        return result

    def sample(self):
        a = perf_counter()
        status = self.collect(self.query)
        b = perf_counter()
        _check(status == 0 and b-a <= .050, "late_collection")
        arrays = [self._array(h) for h in self.handles]
        first = arrays[0]
        _check(all(x.keys() == first.keys() for x in arrays), "counter_set")
        ticks = next(iter(first.values()))[0]
        _check(all(t == ticks for group in arrays for t, _ in group.values()), "clock_mismatch")
        return ((a+b)*.5, ticks, {name: [group[name][1] for group in arrays] for name in first})


def _valid(span, dt, raw):
    _check(.10 <= span <= .75, "interval_length")
    _check(type(dt) is int and dt > 0 and abs(dt/_NS100-span) <= .040, "timer_reset")
    _check(type(raw) is dict and raw, "no_processors")
    for name, counters in raw.items():
        _check(type(name) is str and _NAMES.fullmatch(name) and type(counters) is list and
               len(counters) == 3, "processor_record")
        _check(all(type(x) is int and 0 <= x <= dt for x in counters), "counter_range")


def _interval(left, right):
    a, t, before = left
    b, u, after = right
    try:
        _check(before is not None and after is not None, "missing_sample")
        _check(before.keys() == after.keys(), "changed_processors")
        _check(0 < t < u <= _MAX and all(0 <= x <= _MAX for data in (before, after)
               for counts in data.values() for x in counts), "timer_reset")
        raw = {k: [y-x for x, y in zip(v, after[k], strict=True)] for k, v in before.items()}
        _valid(b-a, u-t, raw)
        return dict(begin=a, end=b, valid=True, reason="", ticks=u-t, raw=raw)
    except ValueError as exc:
        return dict(begin=a, end=b, valid=False, reason=str(exc))


def percentages(row):
    """Return [busy, DPC, ISR] percentages per logical CPU, or {} for a gap."""
    _check(type(row) is dict and type(row["valid"]) is bool and
           all(type(row[k]) in (int, float) and math.isfinite(row[k]) for k in ("begin","end"))
           and row["end"] > row["begin"], "interval_order")
    if not row["valid"]:
        _check(bool(row["reason"]) and "raw" not in row and "ticks" not in row, "bad_gap")
        return {}
    _check(row["reason"] == "", "bad_interval")
    dt, raw = row["ticks"], row["raw"]
    _valid(row["end"]-row["begin"], dt, raw)
    return {k: [(dt-idle)*100./dt, dpc*100./dt, irq*100./dt] for k, (idle,dpc,irq) in raw.items()}


class Watch:
    """Use as a context manager. Startup needs one PDH baseline before timing."""
    def __init__(self):
        self.stop, self.ready = Event(), Event()
        self.rows, self.status = [], "starting"
        self.worker = Thread(target=self._loop, daemon=True, name="PDH clock")

    def _loop(self):
        try:
            query = _Query()
            try:
                previous = query.sample()
                self.status = "ok"
                self.ready.set()
                wake = perf_counter()+PERIOD
                while not self.stop.wait(max(0., wake-perf_counter())):
                    try:
                        current = query.sample()
                    except ValueError:
                        current = (perf_counter(), None, None)
                    self.rows.append(_interval(previous, current))
                    previous = current
                    wake += PERIOD
                    if wake <= perf_counter():
                        wake = perf_counter()+PERIOD
            finally:
                query.close(query.query)
        except ValueError as e:
            self.status = str(e)
        except Exception:
            self.status = "pdh_unavailable"
        finally:
            self.ready.set()

    def __enter__(self):
        self.worker.start()
        if not self.ready.wait(8.):
            self.stop.set()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.worker.join(3.)

    def seal(self):
        _check(self.stop.is_set(), "sampler_running")
        if self.worker.is_alive():
            return dict(schema=SCHEMA, period_s=PERIOD, status="pdh_timeout", rows=[])
        return dict(schema=SCHEMA, period_s=PERIOD, status=self.status, rows=list(self.rows))


def inside(data, a, b):
    """Aggregate complete interior windows. Never ascribe interrupts to one NIC."""
    _check(data["schema"] == SCHEMA and data["period_s"] == PERIOD and
           type(data["rows"]) is list and math.isfinite(a) and math.isfinite(b) and a < b,
           "sampling_header")
    rejected, totals = Counter(), {}
    end = -math.inf
    valid = ticks = 0
    covered = 0.
    for row in data["rows"]:
        values = percentages(row)
        _check(end <= row["begin"], "overlapping_intervals")
        end = row["end"]
        if row["begin"] < a or end >= b:
            continue
        if not values:
            rejected[row["reason"]] += 1
            continue
        if totals and totals.keys() != values.keys():
            rejected["changed_processors"] += 1
            continue
        valid += 1
        ticks += row["ticks"]
        covered += end-row["begin"]
        for name, counters in row["raw"].items():
            prev = totals.setdefault(name, [0,0,0])
            for i, x in enumerate(counters):
                prev[i] += x
    cores = {name: dict(busy_pct=(ticks-idle)*100./ticks, dpc_pct=dpc*100./ticks,
                        isr_pct=irq*100./ticks) for name,(idle,dpc,irq) in totals.items()}
    state = data["status"]
    if state == "ok" and not valid:
        state = "no_valid_intervals"
    return dict(status=state, intervals=valid+sum(rejected.values()), valid=valid,
                invalid=sum(rejected.values()), invalid_reasons=dict(rejected),
                seconds=covered, coverage_pct=covered*100./(b-a), sample_hz=valid/(b-a), cores=cores)
