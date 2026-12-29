"""A bounded live stage. A geometry result is always paired with its own wire bytes."""
import threading
import time
from collections import deque, Counter
import numpy as np
from udp_contest_v9 import CLOCK
from .. import dashboard as d, measure as m
from .tracking import Tracker
from . import cadence
from .observability import view as assess_view


def quantiles(items):
    if not len(items):
        return {}
    q = np.percentile(np.asarray(items), [0, 5, 50, 95, 100], axis=0).tolist()
    return dict(zip(("min", "p05", "median", "p95", "max"), q))


class Rates:
    """Capture cadence, intact receiver frames and solves are separate quantities."""
    def __init__(self, kind=30):
        self.kind = kind
        self.rx = deque(maxlen=120)
        self.pc = deque(maxlen=120)
        self.first = self.last = None
        self.totals = Counter()
        self.reasons = Counter()
        self.modes = Counter()
        self.plane = deque(maxlen=18000)
        self.latency = deque(maxlen=18000)
        self.wire = deque(maxlen=18000)
        self.blocks = Counter()
        self.onset = self.done = None
        self.last_solved = None
        self.run = self.peak = 0
        self.valid_span = True

    def ingest(self, rows):
        for r in rows:
            c = r["certificate"]
            cadence.certify(c, self.kind)
            pos = (r["frame_id"], c["tick"], r["seconds"])
            if self.first is None:
                self.first = pos
            if self.last:
                n = (pos[0]-self.last[0]) & 0xffffffff
                ticks = (pos[1]-self.last[1]) & 0xffffffffffffffff
                if not cadence.interval(ticks, n, self.kind, .024, .047):
                    self.rx.clear()
                    self.valid_span = False
                    self.totals["bad_clock"] += 1
                else:
                    self.totals["missing"] += n-1
            self.rx.append(pos)
            self.totals.update(received=1, ccl=int(c["found"]), loc_errors=int(c["loc_error"]),
                               late_alerts=int(c["alert_ms"] > 50.))
            self.wire.append((abs(c["skew_lines"]), c["alert_ms"], c["location_ms"],
                              c["commit_ms"], c["invalid"]/3072., 100.-c["excluded"]/3072.))
            self.last = pos

    def result(self, meta, outcome, latency, age):
        now = time.perf_counter()
        self.totals["analysed"] += 1
        self.onset = self.onset or now
        self.done = now
        self.modes[outcome["mode"]] += 1
        self.reasons[outcome["reason"] or "accepted"] += 1
        self.pc.append((now, outcome["stable"], outcome.get("volume", False)))
        if outcome.get("volume"):
            self.totals["solids"] += 1
        self.latency.append((latency, age))
        key = meta["frame"]["id"]
        continuous = self.last_solved is not None and (key-self.last_solved) & 0xffffffff == 1
        self.last_solved = key
        if outcome["stable"]:
            a = outcome["plane"]
            self.totals["faces"] += 1
            self.run = (self.run if continuous else 0)+1
            self.peak = max(self.peak, self.run)
            self.plane.append([*a["observed"], *a["xyz"], a["sigma_px"]])
        else:
            self.run = 0

    def rates(self):
        out = dict(sensor=0., intact=0., processed=0., faces=0., solids=0., counts=dict(self.totals))
        if len(self.rx) >= 2:
            a, b = self.rx[0], self.rx[-1]
            dt = (b[1]-a[1]) & 0xffffffffffffffff
            if dt and b[2] > a[2]:
                out["sensor"] = ((b[0]-a[0]) & 0xffffffff)*CLOCK/dt
                out["intact"] = (len(self.rx)-1)/(b[2]-a[2])
        if len(self.pc) >= 2:
            elapsed = self.pc[-1][0]-self.pc[0][0]
            if elapsed > 0.:
                out["processed"] = (len(self.pc)-1)/elapsed
                out["faces"] = (sum(row[1] for row in self.pc)-self.pc[0][1])/elapsed
                out["solids"] = (sum(row[2] for row in self.pc)-self.pc[0][2])/elapsed
        return out

    def report(self):
        out = dict(totals=dict(self.totals), modes=dict(self.modes), reasons=dict(self.reasons),
                   longest_continuous_faces=self.peak,
                   model_ms_and_rx_to_ready_ms=quantiles(self.latency),
                   face_horizontal_vertical_xyz_sigma=quantiles(self.plane),
                   abs_skew_alert_location_commit_invalid_trusted=quantiles(self.wire),
                   window_limit=self.wire.maxlen, valid_interval=self.valid_span)
        if self.first and self.last and self.first != self.last and self.valid_span:
            a, b = self.first, self.last
            n = self.totals["received"]
            expected = n+self.totals["missing"]
            dt = (b[1]-a[1]) & 0xffffffffffffffff
            elapsed = b[2]-a[2]
            if elapsed > 0. and dt:
                window = elapsed + dt/CLOCK/(expected-1)
                out.update(first=a[0], last=b[0], expected=expected, seconds=elapsed,
                           hardware_hz=(expected-1)*CLOCK/dt, rx_hz=(n-1)/elapsed,
                           processor_hz=self.totals["analysed"]/window,
                           face_hz=self.totals["faces"]/window,
                           solid_hz=self.totals["solids"]/window)
        return out


class Stream:
    def __init__(self, rx, geom, observer=None, *, automatic=False, diagnostics=False, chart=False,
                 registration_grid=None, refinement="seed", profiler=None, split_surface=False):
        self.rx, self.geom = rx, geom
        self.observer = observer
        self.profiler = profiler
        self.marker = None
        self.chart = chart and geom.wire.epoch == 99
        self.side = None
        if split_surface and not (self.chart and automatic and registration_grid is not None
                                  and refinement == "refine"):
            raise ValueError("split surface requires registered E99 chart metrology")
        if self.chart:
            from .survey import Proposals, Locator
            self.tracker = Proposals()
            self.marker = Locator(self.tracker)
        else:
            self.tracker = Tracker()
            if geom.wire.epoch == 99:
                from .surface_stage import Marker
                self.marker = Marker()
        self.auto = None
        self.turn_scope = None
        self._registered = automatic and registration_grid is not None
        if automatic:
            if registration_grid is None:
                from .automatic import Automatic
                self.auto = Automatic(geom)
            else:
                kernels = None
                if refinement == "refine":
                    from ..v19.track_session import Automatic
                    from ..v19 import fast_track
                    kernels = fast_track.connect()
                else:
                    from ..v19.session import Automatic
                # Registered refined poses need independent support in each
                # half of the burst. A single good half can hide a moving box.
                self.auto = Automatic(geom, registration_grid, refinement=refinement,
                                      temporal_guard=refinement == "refine", kernels=kernels,
                                      open_faces=bool(split_surface and cadence.speed(geom) == 42))
        self.optical = None
        if diagnostics:
            from .rect_quality import Watch
            self.optical = Watch()
        self.rates = Rates(cadence.speed(geom))
        self.handoff = self.available = None
        if split_surface:
            from .side_lane import SideLane
            self.side = SideLane(self.tracker, self.marker, adaptive=self.rates.kind == 42)
            if self.rates.kind == 42:
                from .handoff import Handoff, available
                self.handoff = Handoff()
                self.available = available
        # Only the bounded E99 path requests the optional fused copy.
        # Sensor identity and packed-byte binding are still checked separately.
        self.unpack = getattr(self.auto.kernels, "unpack", None) if self.available else None
        self.stop = threading.Event()
        self.worker = threading.Thread(target=self.run, name="panel", daemon=True)
        self.ready = threading.Condition()
        self.output = None
        self.fault = ""
        self.sent = 0

    def publish(self, value):
        with self.ready:
            if self.handoff:
                self.handoff.publish(self.output, value)
            self.output = value
            self.ready.notify_all()

    def _automatic(self, ring, meta, planes):
        # Only the panel thread changes the solver. A launch takes a snapshot
        # of compact; no second worker or ring is allocated for steep turns.
        scope = getattr(self, "turn_scope", None)
        if (not scope or scope[0] != meta["rx_generation"] or
                time.perf_counter() >= scope[1]):
            return self.auto.update(ring, meta, planes)
        previous = self.auto.compact
        try:
            self.auto.compact = True
            return self.auto.update(ring, meta, planes)
        finally:
            self.auto.compact = previous

    def _collect_withdrawn(self):
        # Only the panel thread owns session state. After reset, the old
        # worker may still be unwinding an eight-exposure search. Keep the
        # slot until it is done, but don't pin its result until the next
        # good exposure. Current jobs still need the normal admission path.
        if not self._registered:
            return
        session = self.auto
        pending = session.pending
        if (pending is not None and pending.serial != session.serial
                and session.job is not None and session.job.done()):
            session._advance(time.perf_counter())
            self.rates.totals["collected_after_reset"] += 1

    def run(self):
        prev = None
        ready = getattr(self.rx, "frame_ready", None)
        try:
            while not self.stop.is_set() and not self.rx.closed:
                # Arm *before* taking the ring snapshot. An arrival during
                # inspection will wake the next iteration immediately.
                if ready is not None:
                    ready.clear()
                self.ingest()
                gen, ring, rate, counts = self.rx.read(time.perf_counter())
                if not ring:
                    if prev is not None:
                        if self.side:
                            self.side.reset()
                        else:
                            self.tracker.reset()
                            if self.marker:
                                self.marker.reset()
                        if self.auto:
                            self.auto.reset()
                        if self.optical:
                            self.optical.reset()
                        self.publish(None)
                        prev = None
                    self._collect_withdrawn()
                    (ready.wait(.025) if ready is not None else self.stop.wait(.003))
                    continue
                self._collect_withdrawn()
                if (self.available is not None and
                        self.available(prev, gen, ring, time.perf_counter())):
                    # The newest remains in the receiver. On the next loop
                    # process it immediately, without requesting a new packet.
                    ring = ring[:-1]
                    self.rates.totals["adjacent_analysis"] += 1
                key = d.tag(ring[-1])
                if prev == (gen, key):
                    (ready.wait(.025) if ready is not None else self.stop.wait(.0015))
                    continue
                f = ring[-1]
                prev = gen, key
                start = time.perf_counter()
                stats = self.rates.rates()
                cadence.certify(f["certificate"], self.rates.kind)
                meta = d.info(self.geom, f, rate, stats["sensor"], counts, start)
                if self.rates.kind == 42:
                    meta["capture_class"] = 42
                if self.geom.wire.epoch == 99:
                    meta["confidence_layout"] = "axes_r4_q6_v11"
                meta.update(rx_generation=gen, origin="hardware", live=True,
                            weak_eye=cadence.weak_eye(*meta["luma"]))
                low = not cadence.binocular(meta)
                if low:
                    self.rates.totals["weak_eye_"+str(meta["weak_eye"])] += 1
                if self.optical:
                    if low:
                        self.optical.reset()
                    else:
                        meta["optical"] = self.optical.update(gen,f,meta)
                before_planes = time.perf_counter()
                # Preserve the admission/reset calls on every exposure. Both
                # reject low light before accessing the copied geometry planes.
                # The immutable camera payload is still available to the UI.
                planes = ()
                if not low:
                    prepared = self.unpack(f) if self.unpack is not None else None
                    planes = prepared if prepared is not None else m.planes(f)
                    if prepared is not None:
                        self.rates.totals["planar_copy"] += 1
                before_tracker = time.perf_counter()
                if self.side:
                    occupied = self.auto.live is not None or self.auto.preview is not None
                    request = self.side.start(f, meta, planes, occupied=occupied)
                else:
                    outcome = self.tracker.update(meta, planes)
                before_auto = time.perf_counter()
                if self.auto:
                    meta["solid"] = self._automatic(ring, meta, planes)
                    if not self.side:
                        outcome["volume"] = meta["solid"]["state"] == "live"
                before_surface = time.perf_counter()
                if self.side:
                    outcome, meta["surface"] = self.side.finish(request, f, meta, planes, start)
                elif outcome.get("stable") and outcome.get("plane") and not outcome.get("volume"):
                    outcome["view"] = assess_view(outcome["plane"], meta["cam"])
                if self.marker and not self.side:
                    # Marker also applies tracking.allowed before data access,
                    # resets its proposal history and timestamps the refusal.
                    meta["surface"] = self.marker.update(f, meta, outcome, planes)
                now = time.perf_counter()
                latency = (now-start)*1000.
                age = (now-f["seconds"])*1000.
                self.rates.result(meta, outcome, latency, age)
                meta = dict(meta, tracking=outcome, rates=self.rates.rates(),
                            process_ms=latency, age_ms=age)
                self.publish((gen, f, meta))
                if self.profiler is not None:
                    self.profiler.result(f, meta, (start, before_planes, before_tracker, before_auto,
                                                   before_surface, now, time.perf_counter()))
                if self.observer:
                    self.observer(gen, ring, meta)
                # The receiver, handoff and submitted jobs own their inputs.
                # An idle panel or a run of dark frames must not keep another
                # reference to the previous unpacked planes or raw exposure.
                ring = f = prepared = planes = request = outcome = meta = None
        except Exception as exc:
            self.fault = type(exc).__name__+" "+str(exc)[:120]
            import traceback
            traceback.print_exc()
        finally:
            self.publish(None)

    def ingest(self):
        rows = self.rx.drain()[0]
        self.rates.ingest(rows)
        if self.profiler is not None:
            self.profiler.ingest(rows)

    def head(self, after="", timeout=.085, *, with_points=False):
        started = time.perf_counter()
        end = started+timeout
        with self.ready:
            while self.output and self.output[2]["key"] == after:
                remaining = end-time.perf_counter()
                if remaining <= 0.:
                    break
                self.ready.wait(remaining)
            item = latest = self.output
            if with_points and self.handoff:
                item = self.handoff.choose(latest, after, time.perf_counter())
        if not item or self.rx.closed or self.fault:
            return dict(live=False, origin="hardware", fault=bool(self.fault)), None
        gen, f, meta = item
        now = time.perf_counter()
        cur, ring, _, _ = self.rx.read(now)
        if item is not latest and (not ring or d.tag(ring[-1]) != latest[2]["key"]
                                   or now-f["seconds"] >= self.handoff.max_age):
            # Another exposure arrived during the handoff. Prefer the most
            # recent analysed information. Never add a new period of delay.
            gen, f, meta = latest
            with self.ready:
                self.handoff.counts["superseded"] += 1
        if gen != cur or not ring or now-f["seconds"] >= .25:
            return dict(live=False, origin="hardware", fault=False), None
        if meta["key"] == after:
            return None, None
        # A long poll can start before this exposure even arrives. The
        # browser subtracts ONLY the measured server wait, never the transfer,
        # verification or paint time, when withdrawing an old observation.
        info = dict(meta, age_ms=1000*(now-f["seconds"]), held_ms=1000*(now-started))
        if with_points and self.geom.wire.epoch == 99:
            if len(f["xyz8"]) != 1599*64 or f["cfg_epoch"] != 99:
                raise ValueError("missing E99 payload")
            info["xyz8"] = dict(slots=1599*8, valid=f["xyz_count"], crc=f["xyz_crc"],
                                version=1, frame=f["frame_id"], raw_crc=f["crc32"])
            if with_points == "split":
                # Both immutable buffers belong to this exact published frame.
                # The socket can write them in sequence without another 2.25 MB copy.
                return info, (f["raw"], f["xyz8"])
            return info, f["raw"]+f["xyz8"]
        return info, f["raw"]

    def __enter__(self):
        self.worker.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.worker.join(8.)
        if self.worker.is_alive():
            raise RuntimeError("panel did not finish")
        if self.side:
            self.side.close()
        if self.chart:
            self.tracker.close()
        if self.auto:
            self.auto.close()
        if self.optical:
            self.optical.close()
        self.ingest()
        if not exc[0] and self.fault:
            raise RuntimeError(self.fault)
