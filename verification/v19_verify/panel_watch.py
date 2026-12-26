"""Simultaneous HDMI counter and paired UART witness. Status opcode 0 only.

The only output is a set of scalar counters and exposure IDs, not an image.
Counters reflect the FPGA raster generator, not the portable display.
"""
from collections import Counter
from statistics import median
from secrets import randbelow
import struct
from threading import Event, Thread
import time
from types import SimpleNamespace

from dev_roll import require, read, save
from dev_pixels import RESULTS, sha, get
import raster_meter as meter
import camera_policy as dim_receiver


def settings(rows, identities, *, binding=None):
    """Summarize validated C1 commits, including IDs not received via UDP."""
    extended=dim_receiver.enabled(binding)
    require(rows and len(rows)==len(identities), "C1 illumination records missing")
    for r,i in zip(rows,identities):
        require(len(r)==6 and all(type(n) is int for n in r) and r[0]==i and
                0<=r[1]<=255*192 and 0<=r[2]<=255*192 and
                dim_receiver.permitted(r[3],r[4],extended) and 0<=r[5]<256,
                "invalid C1 illumination record")
    def scale(k):
        v=[r[k] for r in rows]
        return [round(x/192.,3) for x in (min(v),median(v),max(v))]
    return dict(commits=len(rows), left_min_median_max=scale(1), right_min_median_max=scale(2),
                exposure_q4_min_max=[min(r[3] for r in rows),max(r[3] for r in rows)],
                gain_min_max=[min(r[4] for r in rows),max(r[4] for r in rows)],
                dark=sum(bool(r[5]&16) for r in rows),
                dark_at_ceiling=sum(r[5]&20==20 for r in rows))


class Watch:
    def __init__(self, binding=None):
        self.optics = []
        self.pairs = []
        decoder=dim_receiver.decode if dim_receiver.enabled(binding) else meter.camera
        self.bus, self.rows = meter.Bus(self.observe, self.observe_pair, decoder), []
        self.stop, self.ready = Event(), Event()
        self.failure = None

    def observe(self, r):
        self.optics.append([r["pair"],round(192*r["y_l"]),round(192*r["y_r"]),
                            r["exposure_q4"],r["gain_code"],r["decision"]])

    def observe_pair(self, raw):
        # The status word predates both C1 and D1 and lacks their checksum.
        # Keep only diagnostic counters alongside the two original witnesses.
        _,led,init,pair,dt,lines,stale,lost = struct.unpack("<HBBIihHI",raw)
        self.pairs.append([pair,dt,lines,stale,lost,led,init])

    def _loop(self):
        from hdmi_uart_win import open_port
        nonce = randbelow(65536)
        with open_port(921600) as port:
            while True:
                first = time.perf_counter()
                reply = self.bus.query(port, (nonce+len(self.rows))&65535)
                self.rows.append(dict(reply, entered=first, finished=time.perf_counter()))
                self.ready.set()
                if self.stop.is_set():
                    break
                while time.perf_counter()-first < 1.:
                    self.bus.push(port.read(128))

    def _read(self):
        try:
            self._loop()
        except Exception as err:
            self.failure = type(err).__name__+": "+str(err)[:120]
            self.ready.set()

    def __enter__(self):
        self.worker = Thread(target=self._read, daemon=True, name="COM9 status only")
        self.worker.start()
        if not self.ready.wait(15) or self.failure:
            self.stop.set()
            self.worker.join(5)
            raise RuntimeError(self.failure or "missing first status")
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.worker.join(5)
        if not exc[0]:
            require(not self.worker.is_alive() and not self.failure, self.failure or "late COM9")

    def seal(self, station, browser):
        return save("panel", dict(station=station, browser=browser, start=sha(RESULTS/station/"start.json"),
                    samples=self.rows, c1=self.bus.c1, d1=self.bus.d1, counts=dict(self.bus.cnt),
                    illumination=self.optics, unscored_pairs=self.pairs,
                    images=False, verified_monitor=False))


def load(name, station, browser):
    item = read(name)
    require(item["station"] == station and item["browser"] == browser and
            item["start"] == sha(RESULTS/station/"start.json") and not item["images"]
            and not item["verified_monitor"], "raster session mismatch")
    bus = SimpleNamespace(c1=item["c1"],d1=item["d1"],cnt=Counter(item["counts"]))
    counters = meter.summarize(item["samples"], bus, 42)
    if "illumination" in item:
        binding=get(RESULTS/station/"start.json")["binding"]
        counters["illumination"]=settings(item["illumination"], bus.c1, binding=binding)
    both = set(bus.c1) & set(bus.d1)
    return (item["samples"], counters, both)


def compare(witness, start, end, received, painted):
    rows, result, both = witness
    require(rows[0]["finished"] <= start < end <= rows[-1]["entered"] and
            all(a["entered"]<=a["finished"]<=b["entered"] for a,b in zip(rows,rows[1:])),
            "UART did not cover this browser window")
    rx = {r[1] for r in received if start<=r[0]<end}
    # The first draw may be from a receipt just before the common window.
    missing = (set(painted)|rx)-both
    return dict(seconds=result["host_elapsed_s"], scan_hz=result["raster_hz_host"],
                preview_hz=result["preview_hz_host"], counts=result["deltas"],
                internal_ok=result["internal_ok"], issues=result["errors"],
                illumination=result.get("illumination"), identifiers_match=not missing,
                c1_d1=len(both), browser_matches=len(set(painted)&both), rx_matches=len(rx&both),
                missing=len(missing), all_match=result["internal_ok"] and not missing,
                screen_verified=False)
