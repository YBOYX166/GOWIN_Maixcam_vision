"""Software integration: automatic three-stop measurements on repaired pixels.

The optical stimulus is synthetic. No board, network socket or hardware
authorization. Use the direct diagnostic control before scoring packets.
The control and packet runs both apply the true boundary of a Q4 identity
map. Only the control uses walk.History. The packet branch must obtain
every STILL from ExpressDuplex, including its Join, seal and release times.
"""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from hashlib import sha256
import json
from time import perf_counter as clock, sleep, thread_time

from one_ahead import (History, Session, CLOSE, SEED, PROFILE, STEP, Timing, audit_clock,
                       decisions, sequence, np, room, require)
from mixed import ExpressDuplex, Observed, native, w, PERIOD, HISTORY, SLOTS, TOTAL, codec
from geometry_v11.v20.auto_pose.timeline import LAG
from mixed import prepare_history

MODES = dict(held="turn", swap="swap", lost="lost")
N = 576
EMPTY = dict(analytic_only=True, authorized=False, firmware=False, device=False, display=False,
             socket=False, statistical_accuracy=False)
SCOPE = "walk-Q4-paired-v1"


def ingress_memory(seq):
    """Keep the global guard intact and distinguish a local peak from system pressure."""
    try:
        return room()
    except ValueError as exc:
        if str(exc) != "memory_guard":
            raise
        import psutil
        m = psutil.Process().memory_info()
        raise ValueError("memory_guard: seq=%d peak=%.1f MiB current=%.1f MiB free=%.1f MiB" %
                         (seq, getattr(m, "peak_wset", m.rss)/2**20, m.rss/2**20,
                          psutil.virtual_memory().available/2**20)) from exc


def schedule(camera, name):
    poses = tuple(sequence(camera.left.angles, MODES[name], overlap=True, hold=True))
    require(len(poses) == N, "wrong_sequence")
    camera.templates(poses)
    room()
    return poses


def controller(camera, name, command, *, live, still, profile=PROFILE):
    source = sha256(f"{SCOPE}/{SEED}/{MODES[name]}/1/1".encode()).hexdigest()
    return Session(profile, camera.cam, source=source, grid_sha=camera.grid_sha, mode="extent",
                   confirmed=True, same_support=True, fixed=False, native_crc=still,
                   live_crc=live, authorize=command, rebin=True, packed=True)


def deliver(engine, live, arm, states):
    compatible, asked, prior, reason = engine.live(live, arm)
    valid = engine.publishable(compatible, prior)
    done = clock()
    if done-live.complete_s >= .120:
        raise ValueError(f"expired_callback: seq={live.seq} age_ms={(done-live.complete_s)*1000.:.2f}"
                         f" session={engine.failure}")
    states.append((live.seq, valid, bool(valid and asked), reason))
    return done


def slot_delays(rows):
    """Report source delay separately from the existing receive-age gate."""
    elapsed = [t.callback-t.due for t in rows]
    return dict(callback_120_ms_past_slot=sum(t >= .120 for t in elapsed),
                max_slot_to_callback_ms=round(max(elapsed)*1000, 3))


def direct(name, *, native_control=True):
    """Independent control, decoded frames and virtual 90-period history."""
    from triple_source import DirectCamera
    room()
    camera = DirectCamera(SEED)
    if native_control:
        camera.receiver()
    poses = schedule(camera, name)
    history = History(offload=True)
    engine = controller(camera, name, history.authorize, live={}, still={})
    digest, rows, states, observed = sha256(), [], [], []
    start_cpu = thread_time()
    def load():
        now = clock()
        def ms(values):
            return np.round(1000*np.percentile(values, [50,95,100]),2).tolist() if values else []
        return dict(native=bool(native_control), elapsed=round(now-origin,3),
                    main_cpu=round(thread_time()-start_cpu,3), n=len(rows),
                    exposure=ms([r.prepared-r.started for r in rows]),
                    callback=ms([r.callback-r.received for r in rows]),
                    gap=ms([b.received-a.received for a,b in zip(rows,rows[1:])]),
                    observed=observed, requests=history.commands, joins=list(history.checks))
    origin = clock()
    try:
        for seq, pose in enumerate(poses, 1):
            if seq % 16 == 0:
                room()
            start = clock()
            f, full = camera.capture(seq, pose, 0 <= history.offset(seq) < 8, worker=history.worker)
            prepared = clock()
            due = origin+seq*STEP
            if prepared < due:
                sleep(max(0., due-clock()))
            end = clock()
            require(end >= due, "clock")
            f = replace(f, first_s=start, complete_s=end)
            digest.update(f.crc.to_bytes(4, "big"))
            notice = history.stage(engine, f, full)
            done = deliver(engine, f, notice, states)
            if history.offset(seq) == CLOSE:
                history.release(engine)
            observed.extend(seq for _ in engine.audit[len(observed):])
            rows.append(Timing(seq, due, start, start, prepared, end, start, end, end,
                               taken=end, staged=end, observer=end, callback=done, post=clock()))
            require(not engine.failure, engine.failure)
            del f, full
    except (ValueError,RuntimeError):
        import sys
        print("UNFINISHED",json.dumps(load(),allow_nan=False), file=sys.stderr,flush=True)
        raise
    finally:
        history.close()
        engine.close()
    require(not engine.failure and history.notice is None, engine.failure or "pending_history")
    return dict(**EMPTY, branch="direct", mode=MODES[name], seed=SEED, grid=camera.grid_sha,
                history_service="virtual_history", commands=history.commands, joins=history.checks,
                direct_load=load(),
                live_digest=digest.hexdigest(), history_digest=history.digest.hexdigest(),
                native_sha256=camera.native_sha256, **slot_delays(rows),
                **decisions(engine, rows, states, observed), peak_mib=room())


def cuts(n, history):
    """One extra split at most. The current quota ends before LIVE completion.

    ExpressDuplex merges equal timestamps LIVE first. Finish the final
    OHX1 batch first so no earlier history packet ties with the deciding
    LIVE packet. Both batches get an actual clock read after the data copy.
    """
    boundary = int(history[-1])+1 if len(history) else n
    start = 0
    while start < n:
        end = min(start+native.BATCH, boundary if start < boundary else n)
        yield start, end
        start = end


class MissingHistory:
    """Only for the negative probe. Inspect actual rows independently of intent."""
    def __init__(self):
        self.seen = np.zeros((SLOTS, codec.TOTAL), dtype=bool)

    def record(self, wire, positions, first):
        # Contiguous header bytes 4..11 are seq, ordinal and packet count.
        # Bounded by 192 rows per carrier. Never index-copy the payload.
        heads = wire[:, 4:12].view(">u4")[positions]
        slots = heads[:, 0].astype(np.int64)-first
        indices = heads[:, 1] >> 16
        require(np.all((slots >= 0) & (slots < SLOTS)) and np.all(indices < codec.TOTAL)
                and np.all((heads[:, 1] & 65535) == codec.TOTAL), "history_header")
        self.seen[slots, indices] = True

    def missing(self, first):
        require(np.count_nonzero(self.seen) == HISTORY-2, "wrong_hole_count")
        return [[1, first+int(slot), int(i)] for slot, i in np.argwhere(~self.seen)]


class BatchFeed:
    """One sender's data; each IOCP-shaped input is stamped before d.batch."""
    def __init__(self, source, *, profile=PROFILE, observed_type=Observed):
        self.source = source
        require(profile.peer[0] == "127.0.0.1" and replace(profile, peer=PROFILE.peer) == PROFILE,
                "loopback_profile")
        self.profile = profile
        self.io = d = ExpressDuplex(profile, source.grid, source.grid_sha, visits=1)
        try:
            prepare_history(d.reserve, 3)
            observed = observed_type(profile, timeout=d.live.timeout)
            observed.lib = d.live.lib
            d.live = observed
        except BaseException:
            d.close()
            raise
        self.buf = native.Buffer()
        self._raw = memoryview(self.buf).cast("B")
        self._data = np.ndarray((native.BATCH, w.LENGTH), np.uint8, self._raw,
                                native.ABI.size, strides=(native.STRIDE, 1))
        self._time = np.ndarray((native.BATCH,), "<f8", self._raw, strides=(native.STRIDE,))
        self._header = np.ndarray((native.BATCH, 2), "<u4", self._raw, 8,
                                  strides=(native.STRIDE, 4))
        self._header[:] = (w.LENGTH, 1)
        self.frames = self.images = self.packets = self.controls = 0
        self.peak = 0.
        self.probe = MissingHistory() if source.fault == "double" else None

    def packets_for(self, wire, control):
        n = len(wire)
        require(wire.dtype == np.uint8 and wire.shape == (n, w.LENGTH)
                and 0 < n <= 2022 and len(control) in (0, 44), "wire_layout")
        history = np.flatnonzero(wire[:, 44] & 2)
        if self.probe is not None and len(history):
            require(len(self.io.records) == 1, "unarmed_history")
            self.probe.record(wire, history, self.io.records[0]["fence"]+1)
        for start, end in cuts(n, history):
            count = end-start
            self._data[:count] = wire[start:end]
            self._time[:count] = clock()
            self.packets += count
            for frame in self.io.batch(self.buf, count):
                require(frame.full or not len(history) or start > history[-1], "history_order")
                yield frame
            if self.io.failure:
                return
        if control:
            self._raw[native.ABI.size:native.ABI.size+44] = control
            native.ABI.pack_into(self._raw, 0, clock(), 44, 1)
            self.controls += 1
            try:
                yield from self.io.batch(self.buf, 1)
            finally:
                self._header[0, 0] = w.LENGTH

    def checked_live(self, frame, carrier):
        d = self.io
        delivery = d.live.last_delivery
        self.source.check_live(frame.seq, d.live.verified, delivery)
        d.live.verified = None
        return carrier, delivery

    def accept(self, frame, carrier):
        """Audit independent source bytes only after the receiver has released."""
        d = self.io
        if not frame.full:
            carrier, delivery = self.checked_live(frame, carrier)
            require(frame.seq == carrier.seq and frame.profile == self.profile and frame.segment == 0
                    and (frame.tick, frame.dt, frame.line_l, frame.line_r) ==
                    (round(PERIOD*frame.seq), 0, 865, 865)
                    and (frame.crc, frame.invalid, frame.excluded, frame.commit_ticks) == carrier.proof
                    and delivery.recovered == carrier.holes, "bad_live")
            self.frames += 1
            # A new command may arrive in this carrier's *last* packet. It
            # must never retroactively arm the LIVE frame just completed.
            arm = None
            if d.records and frame.seq == d.records[-1]["fence"]+1:
                arm = dict(d.records[-1])
                require(arm["arm_s"] <= frame.first_s, "late_arm")
            return frame, arm
        record = dict(d.records[-1])
        index = self.images % 8
        require(not d.failure and d.staged["verified"] == record["generation"] == 1+self.images//8
                and record["first"] == record["fence"]+1 and record["last"] == record["first"]+7
                and frame.seq == record["first"]+index and frame.profile == self.profile
                and record["join"] == dict(live=8, matched=8, complete=1)
                and record["crc"][index] == frame.crc and ("released_s" in record) == (index == 7)
                and record["arm_s"] <= record["first_packet_s"] <= record["wire_end_s"]
                <= record["seal_s"] <= record["decoded_s"] <= frame.complete_s,
                "premature_release")
        self.source.check_still(frame, profile=self.profile)
        self.images += 1
        return frame, record

    def receive(self, seq, pose, due, submitted):
        started = clock()
        if seq % 16 == 0:
            self.peak = max(ingress_memory(seq), self.peak)
        carrier = self.source.prepare(seq, pose)
        wire = self.source.emit(carrier)
        prepared = clock()
        if prepared < due:
            sleep(max(0., due-clock()))
        released = clock()
        require(released >= due and carrier.seq == seq, "future_exposure")
        events = [self.accept(f, carrier) for f in self.packets_for(wire, carrier.control)]
        end = clock()
        if self.io.failure:
            return [], None, self.io.failure
        live, = [f for f, _ in events if not f.full]
        return events, Timing(seq, due, submitted, started, prepared, released,
                              live.first_s, live.complete_s, end), None

    def evidence(self):
        d = self.io
        require(not d.failure and not d.reserve and not d._release and not d.history
                and d.staged["begun"] == d.staged["sealed"] == d.staged["verified"] == 3
                and self.images == len(d.ends) == 24 and self.frames == N and self.controls == 6
                and d.staged["ohx_datagrams"] <= 3*HISTORY and d.mixed > 0 and d.live.counts["live"] == N
                and not d.live.counts["aborted"] and d.live.verified is None, "delivery_counts")
        require(all(b[-1]-a[-1] >= .005 for a,b in zip(d.ends,d.ends[1:])), "schedule_still")
        return dict(data_packets=self.packets, controls=self.controls, mixed_batches=d.mixed,
                    joined_live=sum(r["join"]["matched"] for r in d.records),
                    slots=self.images, decoder=dict(d.live.counts), receiver=dict(d.staged),
                    history_stats=[r["fec"] for r in d.records],
                    seal_to_decode_ms=[round(1.e3*(r["decoded_s"]-r["seal_s"]), 3) for r in d.records],
                    decode_to_last_ms=[round(1.e3*(r["released_s"]-r["decoded_s"]), 3)
                                       for r in d.records])

    def rejection(self):
        d = self.io
        h = d.history
        require(self.probe is not None and len(d.records) == 1 and h is not None
                and h.phase == "rejected" and h.reason == "incomplete" and not d.ends
                and not d._release and h.first == d.records[0]["fence"]+1,
                "unexpected_rejection")
        return dict(data_packets=self.packets, controls=self.controls, frames=self.frames,
                    missing_ohx1=self.probe.missing(h.first), decoder=dict(d.live.counts),
                    receiver=dict(d.staged), history_stats=[dict(h.stats)])


class Transfer:
    """The application sees the decoder's ordered outputs, never the intent."""
    def __init__(self, source, name, *, profile=PROFILE):
        self.source = source
        self.commands = []
        self.engine = controller(source, name, self.request, live={}, still={}, profile=profile)
        self.rows, self.states, self.observed = [], [], []
        self.live, self.history = sha256(), sha256()

    def request(self, generation, seq):
        require(generation == len(self.commands)+1, "wrong_generation")
        self.source.authorize(generation, seq)
        self.commands.append((generation, seq))

    def disclose(self, frame, receipt):
        require(frame.full, "not_still")
        self.history.update(frame.crc.to_bytes(4, "big"))
        self.engine.native_crc[frame.seq] = self.source.native_crc[frame.seq]
        self.engine.still(frame, receipt)
        require(not self.engine.failure, self.engine.failure)

    def dispatch(self, seq, events, timing, submit):
        timing.taken = clock()
        require(timing.received <= timing.ready <= timing.taken < timing.received+.120,
                "expired_receive")
        seen = False
        for frame, receipt in events:
            if frame.full:
                self.disclose(frame, receipt)
            else:
                require(not seen and frame.seq == seq, "wrong_delivery")
                seen = True
                self.engine.live_crc[seq] = self.source.live_crc[seq]
                self.live.update(frame.crc.to_bytes(4, "big"))
                timing.staged = clock()
                submit()
                timing.observer = clock()
                timing.callback = deliver(self.engine, frame, receipt, self.states)
            require(not self.engine.failure, self.engine.failure)
        self.observed.extend(seq for _ in self.engine.audit[len(self.observed):])
        timing.post = clock()
        require(seen, "no_live")
        self.rows.append(timing)


def mixed(name, *, fault="burst"):
    from triple_source import TripleSource
    require(fault in ("double", "burst", "clean") and (fault != "double" or name == "held"),
            "fault_scope")
    room()
    source = TripleSource(SEED, fault=fault)
    poses = schedule(source, name)
    feed = BatchFeed(source)
    stop = None
    try:
        act = Transfer(source, name)
        try:
            room()
            with ThreadPoolExecutor(1, "paired-carrier") as worker:
                origin = clock()
                pending = None

                def issue(i):
                    nonlocal pending
                    require(pending is None, "read_ahead")
                    if i <= N:
                        now = clock()
                        require(now >= origin+(i-1)*STEP, "capture_not_open")
                        pending = worker.submit(feed.receive, i, poses[i-1], origin+i*STEP, now)

                issue(1)
                for seq in range(1, N+1):
                    events, row, stop = pending.result()
                    pending = None
                    if stop:
                        require(fault == "double" and stop == "incomplete" and not feed.images
                                and feed.io.staged["begun"] == 1 and not act.engine.audit
                                and not act.engine.track.permits, "unexpected_transport_cut:"+str(stop))
                        act.engine.cut(stop)
                        ingress = feed.rejection()
                        break
                    act.dispatch(seq, events, row, lambda: issue(seq+1))
                    del events
            if stop is None:
                ingress = feed.evidence()
        finally:
            act.engine.close()
    finally:
        feed.io.close()
    if fault == "double":
        require(stop == "incomplete" and act.engine.failure and not act.engine.audit and
                not any(m or j for _,m,j,_ in act.states), "damaged_history_accepted")
        return dict(**EMPTY, branch=fault, mode=MODES[name], commands=act.commands,
                    error=stop, joint=0, released=feed.images, rejected_at=seq,
                    source=source.report(), ingress=ingress, peak_mib=room())
    require(not act.engine.failure and not feed.io.failure, act.engine.failure or feed.io.failure)
    evidence = source.report()
    return dict(**EMPTY, branch=fault, mode=MODES[name], seed=SEED, grid=source.grid_sha,
                history_service="OHX1_join", commands=act.commands,
                joins=[r["join"]["matched"] for r in feed.io.records],
                live_digest=act.live.hexdigest(), history_digest=act.history.hexdigest(),
                native_sha256=evidence["native_sha256"], source=evidence, ingress=ingress,
                **slot_delays(act.rows),
                timing=audit_clock(act.rows, origin, serial=False),
                **decisions(act.engine, act.rows, act.states, act.observed), peak_mib=room())


def history_repairs(io, visits):
    stats = io["history_stats"]
    require(len(stats) == visits and not io["receiver"].get("foreign")
            and all(not row.get(field) for row in stats
                    for field in ("erasure", "foreign", "other_generation")),
            "unplanned_history_damage")
    # Late matching parity is legitimate after a stripe has its 32 data words.
    return [row.get("recovered", 0) for row in stats]


def confirm_rejection(result):
    """A missing service or an early seal must not pass the double-loss case."""
    source, io = result["source"], result["ingress"]
    s, r, d = source["counts"], io["receiver"], io["decoder"]
    first = result["commands"][0][1]+LAG
    seal = first+CLOSE
    expected = [[1, first, 0], [1, first, 1]]
    require(source["fault"] == "double" and source["commands"] == result["commands"]
            and result["rejected_at"] == source["carriers"] == io["frames"]
            == d["live"] == s["checked_live"] == seal
            and source["captures"] == SLOTS and not source["inspected"]
            and not source["queued_slots"] and s["controls"] == io["controls"] == 2
            and s["ohx1"] == HISTORY and r["ohx_datagrams"] == HISTORY-2
            and s["data_sent"] == io["data_packets"] == seal*TOTAL+HISTORY-2
            and s["lost_history"] == 2 and not s["lost_original"] and not s["lost_parity"]
            and source["missing_ohx1"] == io["missing_ohx1"] == expected
            and r["begun"] == r["rejected"] == 1 and not r.get("sealed") and not r.get("verified")
            and not d.get("aborted") and not d.get("repaired_frames")
            and history_repairs(io, 1) == [0], "wrong_double_loss")


def confirm_transfer(result):
    """Protect packet, source and release accounting independently of FPS."""
    source, io = result["source"], result["ingress"]
    s = source["counts"]
    r, d = io["receiver"], io["decoder"]
    require(source["grid_sha"] == result["grid"] and source["fault"] == result["branch"]
            and source["carriers"] == s["checked_live"] == N and source["commands"] == result["commands"]
            and s["controls"] == io["controls"] == 6 and s["ohx1"] == 3*HISTORY
            and s["data_sent"] == io["data_packets"] and not source["queued_slots"]
            and source["peak_slots"] == 8 and io["mixed_batches"] > 0, "wire_count")
    expected = [f for _, issued in result["commands"] for f in range(issued+LAG, issued+LAG+SLOTS)]
    require(source["captures"] == io["slots"] == io["joined_live"] == 24
            and source["inspected"] == expected
            and source["native_sha256"] == source["released_sha256"] == result["native_sha256"]
            and all(source[k] == result[k] for k in ("live_digest", "history_digest"))
            and r["begun"] == r["sealed"] == r["verified"] == 3 and d["live"] == N,
            "silent_corruption")
    gone = [s.get("lost_"+k, 0) for k in ("original", "parity", "history")]
    require(sum(gone)+s["data_sent"] == N*TOTAL+3*HISTORY
            and s["ohx1"]-gone[-1] == r["ohx_datagrams"]
            and d.get("repaired_packets", 0) == gone[0], "unexplained_loss")
    recovered = history_repairs(io, 3)
    if result["branch"] == "burst":
        # One 30-datagram window starts at the first history opportunity.
        # Its five history packets are the first data of stripes 0 through 4.
        expected_holes = [[g, issued+LAG, stripe*codec.N]
                          for g, issued in result["commands"] for stripe in range(5)]
        require(gone[0] >= N and gone[1] > 0 and gone[2] == 15
                and d.get("repaired_frames") == N and recovered == [5]*3
                and source["missing_ohx1"] == expected_holes,
                "missing_erasure_experiment")
    else:
        require(not any(gone) and not source["missing_ohx1"] and not d.get("repaired_frames")
                and recovered == [0]*3, "not_clean")


def check(name, result, reference=None, *, loopback=False):
    """Identical exposure, three handoffs, refusals and frozen geometry."""
    if loopback:
        require(result["branch"] in ("burst", "clean") and "loopback" in result
                and result["loopback"]["sender"]["periods"] == N, "loopback_scope")
    require(all(result[k] == v for k,v in dict(EMPTY, socket=loopback).items()) and result["mode"] == MODES[name],
            "scope")
    if result["branch"] == "double":
        require(name == "held" and result["error"] == "incomplete"
                and result["released"] == result["joint"] == 0
                and list(map(tuple,result["commands"])) == [(1, 27)], "wrong_cut")
        confirm_rejection(result)
        return dict(rejected=True)
    digest = result.get("native_sha256")
    require(type(digest) is str and len(digest) == 64
            and all(c in "0123456789abcdef" for c in digest), "missing_native_digest")
    require(result["branch"] in ("direct", "clean", "burst") and result["seed"] == SEED
            and result["deliveries"] == N == result["tracked"] == sum(result["status_counts"].values())
            and not result["motion_error"] and result["queue"] <= 12 and not result["solved_late"],
            "incomplete")
    require(list(map(tuple, result["commands"])) ==
            [(1, 27), (2, 149 if name == "swap" else 147), (3, 271)] and result["joins"] == [8]*3
            and result["retired"] == [114, 221 if name == "lost" else 235, N-13]
            and result["stationary"] == [True]*3 and result["visit_reason"] == ["ok"]*3
            and len(result["observed_by"]) == len(result["ready_by"]) == 3
            and all(1 <= a <= b <= N-14 for a,b in zip(result["ready_by"],result["observed_by"])),
            "incomplete_or_expired_stops")
    require(result["decision"] == ("unlinked_prints" if name == "swap" else "ok") and
            result["eligibility"] == [True, True, name != "swap"]
            and result["continuity"] == {"held":"consistent_visible_motion_only",
            "lost":"no_foreground", "swap":"lost_bidirectional_flow"}[name], "wrong_decision")
    if name == "held":
        require(result["joint"] >= result["longest_joint"] > 0
                and result["observed_by"][-1] <= result["first_joint"] <= result["last_joint"] <= N-14
                and not result["vetoes"], "missing_joint")
    else:
        require(result["joint"] == result["longest_joint"] == 0 and result["first_joint"] is None
                and result["last_joint"] is None and
                (name != "lost" or result["status_counts"].get("motion_witness_missing", 0)),
                "false_joint_or_no_opportunity")
    if result["branch"] != "direct":
        require(reference is not None and reference["branch"] == "direct", "need_direct")
        check(name, reference)
        confirm_transfer(result)
        for key in ("grid", "live_digest", "history_digest", "native_sha256", "mode", "plan", "eligibility",
                    "stationary", "decision", "continuity"):
            require(key in reference and result[key] == reference[key], "different_"+key)
    return dict(structure=True, ten_consecutive=result["longest_joint"] >= 10 if name == "held" else None,
                callback_rate=result["mean"] >= 40. and len(result["minimum_counts"]) == 3
                and all(a >= b for a,b in zip(result["minimum_counts"], (40, 200, 400))))


def main():
    parser = ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("branch", choices=("direct", "clean", "burst", "double"))
    parser.add_argument("--name", choices=tuple(MODES), default="held")
    parser.add_argument("--python-control", action="store_true", help="original NumPy control")
    parser.add_argument("--control-sha", help="read the prior direct JSON on stdin, verify its digest")
    args = parser.parse_args()
    control = None
    if args.branch in ("burst", "clean"):
        import sys
        data = sys.stdin.buffer.read(65537).strip()
        require(len(data) < 65536 and sha256(data).hexdigest() == args.control_sha, "control_seal")
        control = json.loads(data)
        require(control["branch"] == "direct", "control_required")
        check(args.name, control)
    require(args.branch == "direct" or not args.python_control, "direct_flag_only")
    result = (direct(args.name,native_control=not args.python_control) if args.branch == "direct"
              else mixed(args.name, fault=args.branch))
    payload = json.dumps(result, sort_keys=True, allow_nan=False, separators=(",",":"))
    print(payload, flush=True)
    print("CHECK", json.dumps(check(args.name, result, control), sort_keys=True),
          sha256(payload.encode()).hexdigest())


if __name__ == "__main__":
    main()
