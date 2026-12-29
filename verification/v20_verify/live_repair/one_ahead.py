"""One in-flight analytic LIVE exposure alongside the current host decision.

Both modes clock the *sender*, before the first packet. No wait, restamping
or read-ahead on the observation side. Compare --serial with the default on
this same clock. The older packet_walk clocks delivery after a local decode.
This is software batch ingress, without a socket, device or OHX1 packets.

Two adjacent LIVE outputs occupy 2 * 4,608,000 bytes. The single producer
reuses one packet store and one decoder. History and tracking retain their
own existing buffers. walk.room guards total process peak and free memory.
"""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, fields
from hashlib import sha256
import json
from time import perf_counter as clock, sleep

from packet_walk import Ledger, PacketCamera, PROFILE, SEED, np, w
from motion_rig import sequence, STEP
from qualify import check
from walk import History, Session, CLOSE, LAG, describe, rates, require, room


class SourceClock:
    """Gate a prepared software exposure before *any* native ABI stamps."""
    def __init__(self, sender):
        self.originals, self.trailer = sender.originals, sender.trailer
        self.times, self.send = sender.times, sender.transmit

    def transmit(self, decoder, start, width):
        self.prepared = clock()
        delay = self.due - self.prepared
        if delay > 0:
            sleep(delay)
        self.released = clock()
        require(self.released >= self.due, "early_source")
        return self.send(decoder, start, width)


def reservation(history, seq):
    """Read only on the session thread. A new n request starts at n+4."""
    require(LAG == 4, "changed_control_lag")
    offset = history.offset(seq)
    if 0 <= offset < 11:
        n = history.notice
        # Bind the three LIVE witnesses too, without creating three STILLs.
        return n["generation"], n["first"], offset < 8
    return None


@dataclass
class Timing:
    seq: int
    due: float
    submitted: float
    started: float
    prepared: float
    released: float
    first: float
    received: float
    ready: float
    taken: float = 0.
    staged: float = 0.
    observer: float = 0.
    callback: float = 0.
    post: float = 0.


class OneAhead:
    """Only one future may exist, including a completed but unconsumed one."""
    def __init__(self, camera, history_worker, origin):
        camera.sender = SourceClock(camera.sender)
        self.camera, self.history_worker, self.origin = camera, history_worker, origin
        self.pool = ThreadPoolExecutor(1, "packet-receive")
        self.pending = None
        self.consumed = 0
        self.closed = False

    def _receive(self, seq, pose, reserve, due, submitted):
        started = clock()
        if seq % 16 == 0:
            room()
        tx = self.camera.sender
        tx.due = due
        need_still = reserve is not None and reserve[2]
        f, full = self.camera.capture(seq, pose, need_still, worker=self.history_worker)
        ready = clock()
        sample = self.camera.ledger.samples[-1]
        require(f.seq == sample.receipt.seq == seq and f.first_s == sample.first_s
                and f.complete_s == sample.complete_s and sample.returned_s <= ready
                and (full is not None) == need_still, "wrong_exposure")
        return f, full, Timing(seq, due, submitted, started, tx.prepared, tx.released,
                               f.first_s, f.complete_s, ready)

    def issue(self, seq, pose, history):
        require(not self.closed and self.pending is None and seq == self.consumed+1,
                "receive_capacity_or_order")
        key = reservation(history, seq)
        submitted = clock()
        require(submitted >= self.origin + (seq-1)*STEP, "future_exposure")
        job = self.pool.submit(self._receive, seq, pose, key, self.origin + seq*STEP, submitted)
        self.pending = seq, key, job

    def take(self, seq, history):
        require(not self.closed and self.pending is not None, "no_pending_receive")
        issued, key, job = self.pending
        require(issued == seq and key == reservation(history, seq), "changed_reservation")
        frame, full, times = job.result()
        times.taken = clock()
        require(times.received <= times.ready <= times.taken
                and times.taken - times.received < .120, "expired_receive")
        self.consumed, self.pending = seq, None
        return frame, full, times

    def close(self):
        self.closed = True
        self.pool.shutdown(wait=True, cancel_futures=True)
        self.pending = None


def audit_clock(rows, origin, *, serial, trace=False):
    """Recompute latency and queue bounds from host times, never nominal FPS."""
    for i, t in enumerate(rows, 1):
        require(t.seq == i and t.due == origin + i*STEP
                and origin+(i-1)*STEP <= t.submitted <= t.started <= t.prepared <= t.released
                and t.due <= t.released <= t.first <= t.received <= t.ready <= t.taken
                <= t.staged <= t.observer <= t.callback <= t.post, "receive_chronology")
        require(t.callback - t.received < .120, "expired_callback")
        if i > 1:
            prev = rows[i-2]
            require(prev.post <= t.taken and prev.received <= t.first
                    and (prev.post <= t.submitted if serial else
                         prev.staged <= t.submitted <= prev.observer), "receive_order")
    pairs = list(zip(rows, rows[1:]))
    spans = dict(worker_wait=("submitted", "started"), preparation=("started", "prepared"),
                 sender_wait=("prepared", "released"), first_packet_lag=("due", "first"),
                 first_to_receive=("first", "received"), receive_to_ready=("received", "ready"),
                 ready_to_take=("ready", "taken"), receive_to_observer=("received", "observer"),
                 observer=("observer", "callback"), receive_to_callback=("received", "callback"),
                 first_to_callback=("first", "callback"), slot_to_callback=("due", "callback"),
                 start_to_callback=("started", "callback"), post_callback=("callback", "post"))
    ms = {k: describe([1000*(getattr(t, b)-getattr(t, a)) for t in rows])
          for k, (a, b) in spans.items()}
    worst = sorted(rows, key=lambda t: t.callback-t.received, reverse=True)[:3]
    report = dict(serial=serial, pending_limit=1, live_plane_bytes_per_output=w.COUNT*5,
                  two_live_outputs_bytes=w.COUNT*10,
                  cadence_s=STEP, clock="absolute first-packet release, unmodified ABI arrivals",
                  source_overruns=sum(t.prepared > t.due for t in rows),
                  callback_past_next_slot=sum(t.callback > t.due+STEP for t in rows),
                  callback_120_ms_past_slot=sum(t.callback-t.due >= .120 for t in rows),
                  capture_started_before_previous_callback=sum(b.started < a.callback for a,b in pairs),
                  first_packet_before_previous_callback=sum(b.first < a.callback for a,b in pairs),
                  ready_before_previous_post=sum(b.ready < a.post for a,b in pairs),
                  over_20_ms_from_receive=sum(t.callback-t.received > .020 for t in rows),
                  ms_p50_p95_max=ms, receive_rates=rates([t.received for t in rows]),
                  worst_receive_to_callback_ms=[
                      dict(seq=t.seq, total=round(1000*(t.callback-t.received), 3),
                           queue=round(1000*(t.taken-t.ready), 3),
                           observer=round(1000*(t.callback-t.observer), 3)) for t in worst])
    if trace:
        names = [f.name for f in fields(Timing)][1:]
        report["columns"] = ["seq"] + names
        report["seconds_from_origin"] = [[t.seq] + [getattr(t, k)-origin for k in names]
                                          for t in rows]
    return report


def decisions(engine, rows, states, observed):
    """Keep the original retired-pose, motion-permit and audit guards."""
    callbacks = [t.callback for t in rows]
    evidence = {"source": {"stop": callbacks[-1]}}
    engine.append_evidence(evidence, {})
    status = evidence["hands_free"]
    report = engine.report or {}
    require(not status["authorized"] and not report.get("metric_authorized"), "bad_authority")
    ready = [int(np.searchsorted(callbacks, a["ready"]))+1 for a in engine.audit]
    permits = {p[0]: p[1:] for p in engine.track.permits}
    joints = [seq for seq, _, joint, _ in states if joint]
    require(len(permits) == len(engine.track.permits) and set(joints) == set(permits),
            "unused_permit")
    require(all(report.get("accepted") and len(observed) == len(ready) == 3
                and seq >= max(ready[-1], observed[-1])
                and permits[seq][1] <= min(permits[seq][2], callbacks[seq-1])
                and permits[seq][2] <= rows[seq-1].received + .020 for seq in joints),
            "unwitnessed_joint")
    require(not any(row[1] for row in states[:18]+states[-14:]), "stale_overlay")
    require(all(seq == entry[0] and (not shown or entry[2])
                for (seq, shown, _, _), entry in zip(states, engine.log, strict=True)),
            "retired_pose")
    events = status["session"]["events"]
    longest = streak = 0
    for _, _, joint, _ in states:
        streak = streak+1 if joint else 0
        longest = max(longest, streak)
    return dict(**rates(callbacks), ready_by=ready, observed_by=observed,
                stationary=[e["stationary"] for e in events], retired=[e["retired"] for e in events],
                tracked=len(engine.track.path), visit_reason=[a["reason"] for a in engine.audit],
                eligibility=[a["eligible"] for a in engine.audit], solved_late=status["solved_after_end"],
                queue=status["peak_queued"], motion_error=status["tracking_error"],
                continuity=(status["tracking"] or {}).get("reason"),
                decision=report.get("reason"), vetoes=report.get("detail", {}).get("vetoes"),
                plan=report.get("detail", {}).get("frozen"), joint=len(joints),
                first_joint=joints[0] if joints else None, last_joint=joints[-1] if joints else None,
                longest_joint=longest, overlays=sum(row[1] for row in states),
                status_counts=dict(Counter(row[3] for row in states)),
                solver_ms=[round(a["add_ms"], 2) for a in engine.audit],
                joint_ms=engine.audit[-1]["solver_ms"] if engine.audit else None)


def replay(name="held", *, serial=False, trace=False, camera_factory=PacketCamera):
    room()
    mode = "turn" if name == "held" else name
    require(mode in ("turn", "swap", "lost"), "unknown_route")
    ledger = Ledger()
    camera = camera_factory(SEED, ledger)
    poses = tuple(sequence(camera.left.angles, mode, overlap=True, hold=True))
    require(len(poses) == 576, "trajectory_length")
    cached = camera.templates(poses)
    room()
    history = History(offload=True)
    source = sha256(f"analytic-pinhole-v1/{SEED}/{mode}/1/1".encode()).hexdigest()
    engine = Session(PROFILE, camera.cam, source=source, grid_sha=sha256(b"identity").hexdigest(),
                     mode="extent", confirmed=True, same_support=True, fixed=False, native_crc={},
                     live_crc={}, authorize=history.authorize, rebin=True, packed=True)
    stream = sha256()
    rows, states, observed = [], [], []
    origin = clock()
    receiver = OneAhead(camera, history.worker, origin)
    try:
        receiver.issue(1, poses[0], history)
        for seq in range(1, len(poses)+1):
            frame, full, t = receiver.take(seq, history)
            stream.update(frame.crc.to_bytes(4, "big"))
            arm = history.stage(engine, frame, full)
            t.staged = clock()
            # Only already authorized history crosses the worker boundary.
            # Any command about to be issued by live(n) starts no earlier than n+4.
            if not serial and seq < len(poses):
                receiver.issue(seq+1, poses[seq], history)
            t.observer = clock()
            valid, joint, old, why = engine.live(frame, arm)
            measured = engine.publishable(valid, old)
            selected = bool(measured and joint)
            t.callback = clock()
            require(t.callback-t.received < .120, "expired_callback")
            states.append((seq, measured, selected, why))
            if history.offset(seq) == CLOSE:
                history.release(engine)
            observed.extend(seq for _ in engine.audit[len(observed):])
            require(not engine.failure, engine.failure)
            t.post = clock()
            rows.append(t)
            del frame, full
            if serial and seq < len(poses):
                receiver.issue(seq+1, poses[seq], history)
        require(receiver.pending is None and receiver.consumed == 576, "unconsumed_receive")
    finally:
        receiver.close()
        history.close()
        engine.close()
    require(not engine.failure, engine.failure)
    timing = audit_clock(rows, origin, serial=serial, trace=trace)
    packets = ledger.report(len(rows))
    packets["dispatch_includes_sender_wait"] = True
    gaps = np.diff([t.callback for t in rows])
    worst = [dict(seq=int(i+2), gap=round(1000*gaps[i], 3),
                  first_packet_lag=round(1000*(rows[i+1].first-rows[i+1].due), 3),
                  receive_to_callback=round(1000*(rows[i+1].callback-rows[i+1].received), 3))
             for i in np.argsort(gaps)[-3:][::-1]]
    return dict(analytic_only=True, authorized=False, firmware=False, device=False, display=False,
                seed=SEED, mode=mode, hold=True, overlap=True, offload=True, staged=True, packed=True,
                paced=True, rebin=True, isolated_identity=False, template_bytes=cached,
                history_service="analytic_walk.History (simulated)", commands=history.commands,
                joins=history.checks, live_digest=stream.hexdigest(), history_digest=history.digest.hexdigest(),
                packets=packets, timing=timing, worst_gaps_ms=worst,
                replay_ms=round(1000*(rows[-1].callback-origin), 3),
                **decisions(engine, rows, states, observed), peak_mib=room())


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--serial", action="store_true", help="submit only after prior host work")
    parser.add_argument("--trace", action="store_true", help="include per-frame relative host times")
    parser.add_argument("--name", choices=("held", "swap", "lost"), default="held")
    args = parser.parse_args()
    result = replay(**vars(args))
    print(json.dumps(result, allow_nan=False, separators=(",", ":")), flush=True)
    print("CHECK", json.dumps(check(args.name, result), sort_keys=True))
