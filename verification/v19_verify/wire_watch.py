"""Read-only counter sampling for a dedicated link, no addresses or camera data.

Never count driver drops while no program is listening. Compare differences
between *interior* snapshots of the same view only, and report the shorter
interval. Counters can include unrelated local discovery traffic; frame IDs,
on-chip timestamps and checksums remain authoritative.
"""
import os
import math
from statistics import median
from threading import Event, Thread
import time

from dev_roll import require, read, save
from dev_pixels import RESULTS, sha


def counter(name):
    import psutil
    row = psutil.net_io_counters(pernic=True, nowrap=False)[name]
    # The CPU sample is from this thread only; skip its first interval below.
    # No per-process inspection, adapter changes or administrator privileges.
    return [row.bytes_recv, row.packets_recv, row.dropin, row.errin,
            psutil.cpu_percent(interval=None), psutil.virtual_memory().available]


class Watch:
    def __init__(self, read_card=counter):
        self.samples = []
        self.stop = Event()
        self.failed = False
        self.read_card = read_card

    def _loop(self):
        try:
            name = os.environ["PG200_ADAPTER"]
            while not self.stop.is_set():
                begin = time.perf_counter()
                values = self.read_card(name)
                self.samples.append([begin, time.perf_counter(), *values])
                self.stop.wait(.25)
        except Exception:
            self.failed = True

    def __enter__(self):
        self.worker = Thread(target=self._loop, daemon=True, name="NIC statistics")
        self.worker.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.worker.join(2.)
        if not exc[0]:
            require(not self.worker.is_alive() and not self.failed and len(self.samples)>2,
                    "no reliable NIC samples; check PG200_ADAPTER and psutil")

    def seal(self, station, browser, processors=None):
        result = dict(station=station, browser=browser, samples=self.samples,
                      start=sha(RESULTS/station/"start.json"), image_data=False)
        if processors is not None:
            result["processors"] = processors
        return save("wire", result)


def inside(samples, a, b, received):
    size = len(samples[0]) if samples else 0
    require(size in (6,8) and all(len(s)==size and math.isfinite(s[0]) and math.isfinite(s[1])
                and s[0]<=s[1] and all(type(v) is int and v>=0 for v in s[2:6])
                and (size==6 or (0<=s[6]<=100 and type(s[7]) is int and s[7]>=0))
                for s in samples) and all(x[1]<=y[0] for x,y in zip(samples,samples[1:])),
            "counter sampling order")
    rows = [s for s in samples if s[0] >= a and s[1] < b]
    require(len(rows)>=2 and all(min(v-u for u,v in zip(x[2:6],y[2:6]))>=0
            for x,y in zip(rows,rows[1:])), "insufficient or reset counters")
    left, right = rows[0], rows[-1]
    t0, t1 = .5*(left[0]+left[1]), .5*(right[0]+right[1])
    received_bytes, packets, discards, errors = [x-y for x,y in zip(right[2:6], left[2:6])]
    load = {}
    if size==8:
        load = dict(cpu_busy_median_pct=round(median(s[6] for s in rows[1:]),1),
                    available_min_mib=min(s[7] for s in rows)//1048576)
    complete = sum(t0 <= row[0] < t1 for row in received)
    return dict(seconds=round(t1-t0,5), max_sample_ms=round(1000.*max(s[1]-s[0] for s in rows),3),
                bytes_received=received_bytes, packets_received=packets, driver_discards=discards,
                receive_errors=errors, complete=complete,
                intervals=len(rows)-1, intervals_with_discards=sum(y[4]>x[4] for x,y in zip(rows,rows[1:])),
                excluded_s=round((b-a)-(t1-t0),5), **load)


def load(name, station, browser):
    values = read(name)
    require(values["station"] == station and values["browser"] == browser and
            values["start"] == sha(RESULTS/station/"start.json") and not values["image_data"],
            "counter session mismatch")
    return values["samples"]
