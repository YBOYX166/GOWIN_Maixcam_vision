"""Boundary loss after a real three-stop permit, using synthetic 720p packets.

The ordinary BatchFeed.receive expects exactly one LIVE per carrier. The
missing carrier below instead goes through BatchFeed.packets_for and stays
pending until the actual duplex detects a sequence gap or a live timeout.
ExpressDuplex stays failed. A separate local diagnostic session observes a
short resumed LIVE stream, preserving the original decoder's high-water mark.
No automatic workstation reconnect, external authority, sockets or hardware.
"""
from argparse import ArgumentParser
from dataclasses import dataclass, replace, asdict
from hashlib import sha256
import json
from time import perf_counter as clock, sleep

import triple_walk as walk
from triple_source import TripleSource
from packet_walk import repair
from geometry_v11.v20.auto_pose import WAIT


require, np, w = walk.require, walk.np, walk.w
TOTAL, STEP, PROFILE = walk.TOTAL, walk.STEP, walk.PROFILE
HOLES = tuple(range(w.LIVE-30, w.LIVE))
RESUMED = 8


def erase(carrier, width):
    """Change only delivery of a pristine, history-free LIVE carrier."""
    require(width in (30, 31) and not carrier.drops and not carrier.holes
            and not carrier.control and not carrier.generation and carrier.still is None
            and carrier.replay == -1 and carrier.wire == tuple(range(TOTAL)),
            "wrong_boundary_carrier")
    return replace(carrier, drops=tuple(range(HOLES[0], HOLES[0]+width)), holes=HOLES)


class BoundarySource(TripleSource):
    """Only a preceding observed permit may schedule the two erasures."""
    target = None

    def arm(self, permitted):
        require(self.target is None and self._sent == permitted and not self._slots
                and self._request is None and len(self.commands) == 3, "premature_fault")
        self.target = permitted+1

    def prepare(self, seq, pose):
        c = super().prepare(seq, pose)
        if self.target is not None and seq in (self.target, self.target+1):
            # Keep TripleSource.emit's own ledger and its single-owner lease.
            self._current = erase(c, 30+seq-self.target)
        return self._current

    def emit(self, carrier):
        rows = super().emit(carrier)
        if carrier.drops:
            width = len(carrier.drops)
            require(len(rows) == TOTAL-width
                    and np.array_equal(rows[:HOLES[0]], carrier.rows[:HOLES[0]])
                    and np.array_equal(rows[HOLES[0]:], carrier.rows[HOLES[0]+width:]),
                    "wrong_erasure")
        return rows


@dataclass(frozen=True)
class Withdrawal:
    reason: str
    observed_s: float
    cut_s: float


class LossGuard:
    """Bridge a sticky transport failure to Session.cut exactly once.

    The ingress owner calls after_batch() before dispatching any output and
    poll() on idle reads. An incomplete datagram set alone cannot revoke or
    confirm an exposure. The transport owns that decision. This never resets
    either component and never admits a frame on the failure boundary.
    """
    def __init__(self, duplex, session):
        self.duplex, self.session = duplex, session
        self.withdrawal = None

    def after_batch(self):
        reason = self.duplex.failure
        if self.withdrawal is None and reason:
            observed = clock()
            self.session.cut(reason)
            self.withdrawal = Withdrawal(reason, observed, clock())
        return self.withdrawal

    def poll(self):
        self.duplex.expire(clock())
        return self.after_batch()


def assert_revoked(engine, event, permits):
    require(event is not None and event.observed_s <= event.cut_s
            and engine.failure == engine.timeline.failure == engine.actor.abort == event.reason
            and engine.track.failure == event.reason and not engine.timeline.latest
            and engine.screen is engine.report is engine.armed is None
            and not engine.actor.visits and not engine.actor.windows and not engine.actor._originals
            and engine.actor.outcome is None and tuple(engine.track.permits) == permits,
            "old_model_survived")


def wait_timeout(guard):
    """Poll both real deadlines. Revoke at the duplex TTL, not at a later
    assembly expiry. Keep polling to make sure the old fragment is retired.
    """
    d = guard.duplex
    stale = d.latest.complete_s+d.ttl
    fragment = d.live.start+d.live.timeout
    limit = max(stale, fragment)+1.
    while True:
        event = guard.poll()
        if event is not None and d.live.active is None:
            require(event.reason == "live_timeout" and event.observed_s >= stale
                    and d.live.counts["timeout"] == 1, "wrong_timeout")
            return event
        require(clock() < limit, "timeout_not_observed")
        sleep(.001)


def check_new(frame, decoder, source, c):
    """Check the actual incremented segment without rewriting the old receipt."""
    receipt = decoder.last_delivery
    require(not frame.full and frame.profile == PROFILE and frame.seq == c.seq
            and frame.segment == 1 and not c.holes and not c.control and not c.generation
            and (frame.tick, frame.dt, frame.line_l, frame.line_r) ==
                (round(c.seq*walk.PERIOD), 0, 865, 865)
            and (frame.crc, frame.invalid, frame.excluded, frame.commit_ticks) == c.proof
            and receipt == repair.Receipt(c.seq, frame.tick, frame.crc, 1, ())
            and decoder.verified == memoryview(source.optics.packed).cast("B"), "bad_new_live")
    decoder.verified = None


def on_slot(source, poses, seq, due):
    c = source.prepare(seq, poses[seq-1])
    rows = source.emit(c)
    if due > clock():
        sleep(max(0., due-clock()))
    require(clock() >= due and not c.control and c.replay == -1, "wrong_slot")
    return c, rows


def serial_delivery(feed, act, guard, poses, origin, seq):
    # A single owner keeps the fault causal. No future exposure is prepared
    # until the current observer has returned. Due times remain absolute.
    events, row, failure = feed.receive(seq, poses[seq-1], origin+seq*STEP, clock())
    require(guard.after_batch() is None and not failure, "unexpected_prefix_cut")
    act.dispatch(seq, events, row, lambda: None)
    return act.states[-1][2]


def through_permit(feed, act, guard, poses, origin):
    for seq in range(1, len(poses)+1):
        if not serial_delivery(feed, act, guard, poses, origin, seq):
            continue
        d, s = feed.io, act.engine
        require(len(s.track.permits) == 1 and len(s.audit) == 3 and s.screen is not None
                and s.report and s.report["accepted"] and not s.report.get("metric_authorized")
                and s.track.evidence["compatible"] and s.timeline.latest == 3,
                "not_a_current_joint")
        n, _, witnessed, deadline = s.track.permits[0]
        row = act.rows[-1]
        require(n == seq and witnessed <= min(row.callback, deadline)
                and deadline <= row.received+.020, "unwitnessed_joint")
        summary = feed.source.report()
        require(act.commands == [(1, 27), (2, 147), (3, 271)] == summary["commands"]
                and feed.images == len(d.ends) == summary["captures"] == 24
                and summary["native_sha256"] == summary["released_sha256"]
                and not d.history and not d._release and not d.reserve
                and d.staged["verified"] == d.staged["sealed"] == len(d.records) == 3
                and d.staged["ohx_datagrams"] == 3*walk.HISTORY
                and all(r["join"] == dict(live=8, matched=8, complete=1)
                        and r["released_s"] <= row.callback for r in d.records),
                "unverified_prefix")
        require(seq+3+RESUMED <= len(poses)-14
                and all(p == poses[seq-1] for p in poses[seq:seq+3+RESUMED]),
                "too_late_to_test_held_pose")
        return seq
    raise ValueError("no_joint_before_tear")


def rupture(feed, act, guard, poses, origin, mode):
    """Exercise the two neighboring loss sizes on the still-held third pose."""
    src, d, s = feed.source, feed.io, act.engine
    joint = through_permit(feed, act, guard, poses, origin)
    src.arm(joint)
    positive, missing = joint+1, joint+2
    current = serial_delivery(feed, act, guard, poses, origin, positive)
    dec = d.live
    require(dec.last_delivery.seq == positive and dec.last_delivery.recovered == HOLES
            and dec.counts["repaired_frames"] == 1 and dec.counts["repaired_packets"] == 30
            and not dec.counts["aborted"] and d.latest.seq == positive
            and s.screen is not None and s.report["accepted"] and s.timeline.latest == 3,
            "positive_not_restored")
    previous = d.latest.complete_s
    permits = tuple(s.track.permits)
    c, wire = on_slot(src, poses, missing, origin+missing*STEP)
    # Replay these two exact missing packets later, after the old segment
    # is irreversibly closed. Do not retain the rest of the packet store.
    late = tuple(c.rows[i].tobytes() for i in (w.LIVE-1, w.LIVE))
    require(not tuple(feed.packets_for(wire, c.control)) and guard.after_batch() is None
            and dec.active == missing and dec.left == 30 and dec.seen.count(0) == 30
            and not any(dec.seen[HOLES[0]:]) and set(dec._blocks) == set(range(1, 30))
            and dec.tail is None and dec.last_delivery is None and dec.verified is None
            and d.latest.seq == s.last.seq == positive and dec.counts["live"] == positive
            and tuple(s.track.permits) == permits, "negative_not_pending")
    started = dec.start
    if mode == "next":
        c, wire = on_slot(src, poses, missing+1, origin+(missing+1)*STEP)
        require(guard.poll() is None, "expired_before_next")
        # The duplex may surface the *new* complete LIVE in the same batch
        # in which _bind detects the gap. Revoke before any application use.
        delivered = []
        for f in feed.packets_for(wire, c.control):
            event = guard.after_batch()
            require(event is not None, "missing_gap_cut")
            delivered.append(f)
        require(len(delivered) == 1 and event.reason == "discontinuous_live"
                and dec.counts["incomplete"] == 1 and not dec.counts["timeout"],
                "wrong_gap")
        check_new(delivered[0], dec, src, c)
        # Test an accidental handoff after cut without making it a callback.
        require(s.live(delivered[0], None) == (False, False, False, event.reason),
                "old_session_redisclosed")
    else:
        event = wait_timeout(guard)
    assert_revoked(s, event, permits)
    require(d.failure == event.reason and dec.active is None and dec.segment == 1
            and dec.counts["aborted"] == 1 and dec.counts["live"] == src._sent-1
            and s.last.seq == positive and s.log[-1][0] == positive,
            "partial_or_relabelled_delivery")
    return dict(first_joint=joint, repaired=positive, repaired_joint=current,
                absent=missing, last_dispatched=s.log[-1][0], reason=event.reason,
                revocation=asdict(event), first_missing_packet_s=started,
                last_valid_complete_s=previous, assembly_timeout_ms=1000*dec.timeout,
                ttl_ms=1000*d.ttl, prior_permits=len(permits),
                gap_to_cut_ms=round((event.cut_s-started)*1000, 3),
                detection_to_cut_ms=round((event.cut_s-event.observed_s)*1000, 3)), late


def replay_stale(decoder, packets):
    """Neither the former terminal nor its absent parity may reopen the gap."""
    live, old, unused = (decoder.counts[k] for k in ("live", "late", "unused_parity"))
    high, segment = decoder.high, decoder.segment
    for packet in packets:
        require(decoder.push(packet, PROFILE.peer, clock()) is None, "late_delivery")
    require(decoder.active is None and (decoder.high, decoder.segment) == (high, segment)
            and decoder.counts["live"] == live and decoder.counts["late"] == old+1
            and decoder.counts["unused_parity"] == unused+1, "reopened_segment")


def native_live(decoder, buf, rows):
    """Only clean LIVE rows after the old duplex has been closed permanently."""
    native = walk.native
    require(len(rows) == TOTAL and not np.any(rows[:, 44] & 2), "late_history")
    view = memoryview(buf).cast("B")
    headers = np.ndarray((native.BATCH, 2), "<u4", view, 8, strides=(native.STRIDE, 4))
    headers[:] = (w.LENGTH, 1)
    data = np.ndarray((native.BATCH, w.LENGTH), "u1", view, native.ABI.size,
                      strides=(native.STRIDE, 1))
    times = np.ndarray((native.BATCH,), "<f8", view, strides=(native.STRIDE,))
    out = []
    for start in range(0, len(rows), native.BATCH):
        chunk = rows[start:start+native.BATCH]
        data[:len(chunk)] = chunk
        times[:len(chunk)] = clock()
        out.extend(decoder.batch(buf, len(chunk)))
    require(len(out) == 1, "resumed_delivery")
    return out[0]


def resume(source, poses, decoder, late):
    """Explicit local restart. Retain sequence and segment, never the old fit.

    Eight fresh images on the unchanged pose are shorter than the selector's
    first request window. No history reply, authorization or fit is injected.
    """
    require(RESUMED < WAIT and decoder.active is None and decoder.high == source._sent,
            "unsettled_restart")
    first = source._sent+1
    buf = walk.native.Buffer()
    issued = []
    key = sha256(f"tear-fresh-diagnostic-v1/{source.seed}/{first}".encode()).hexdigest()
    engine = walk.Session(PROFILE, source.cam, source=key, grid_sha=source.grid_sha, mode="extent",
                          confirmed=True, same_support=True, fixed=False, native_crc={}, live_crc={},
                          authorize=lambda g, n: issued.append((g, n)), rebin=True, packed=True,
                          first_seq=first)
    states, times = [], []
    # A stopped source has no queued exposures. Restart pacing at the real
    # reopening time. The interval between sessions is visible in the report.
    origin = clock()
    try:
        for i in range(RESUMED):
            seq = first+i
            c, rows = on_slot(source, poses, seq, origin+(i+1)*STEP)
            f = native_live(decoder, buf, rows)
            check_new(f, decoder, source, c)
            engine.live_crc[seq] = source.live_crc[seq]
            times.append(walk.deliver(engine, f, None, states))
            require(not engine.failure and not issued and not engine.timeline.entries
                    and not engine.audit and not engine.track.permits and not engine.armed
                    and not engine.future and engine.screen is engine.report is None
                    and not any(states[-1][1:3]), "resurrected_model")
            if not i:
                replay_stale(decoder, late)
            del f
    finally:
        engine.close()
    require(not engine.failure and not engine.track.failure
            and len(engine.log) == len(engine.track.path) == RESUMED
            and not engine.track.permits and not engine.audit and not engine.native_crc,
            "reused_history")
    return dict(first=first, last=states[-1][0], callbacks=len(states), new_requests=len(issued),
                joint=sum(s[2] for s in states), shown=sum(s[1] for s in states),
                origin_s=origin, first_callback_s=times[0], late_rejected=2,
                kind="explicit_local_live_only_restart")


def check(result):
    """Validate the scalar report too, including delivered vs missing frames."""
    mode, fault, post = result["mode"], result["fault"], result["resumed"]
    n, absent = fault["first_joint"], fault["absent"]
    reason = {"next":"discontinuous_live", "timeout":"live_timeout"}[mode]
    event = fault["revocation"]
    require(result["synthetic"] and not result["authorized"] and not result["device"]
            and not result["socket"] and not result["automatic_reconnect"]
            and fault["repaired"] == fault["last_dispatched"] == n+1 == absent-1
            and fault["prior_permits"] >= 1 and fault["reason"] == event["reason"] == reason
            and fault["last_valid_complete_s"] < fault["first_missing_packet_s"]
            <= event["observed_s"] <= event["cut_s"] <= post["origin_s"] <= post["first_callback_s"],
            "unproven_cut")
    if mode == "timeout":
        require(event["observed_s"] >= fault["last_valid_complete_s"]+fault["ttl_ms"]/1000,
                "early_timeout")
    require(post["first"] == absent+1+int(mode == "next")
            and post["last"]-post["first"]+1 == post["callbacks"] == RESUMED
            and post["late_rejected"] == 2 and post["new_requests"] == post["joint"] == post["shown"] == 0,
            "failed_restart")
    d = result["decoder"]
    require(result["history_verified"] == 24 and result["packets"] ==
            post["last"]*TOTAL+3*walk.HISTORY-61 and d.get("live") == post["last"]-1
            and d.get("aborted") == d.get("repaired_frames") == 1
            and d.get("repaired_packets") == 30 and d.get("incomplete", 0) == int(mode == "next")
            and d.get("timeout", 0) == int(mode == "timeout"), "unexplained_loss")
    return dict(repaired=True, revoked=True, fresh_without_model=True)


def run(mode="next"):
    require(mode in ("next", "timeout"), "fault_mode")
    walk.room()
    source = BoundarySource(walk.SEED, fault="clean")
    poses = walk.schedule(source, "held")
    feed = walk.BatchFeed(source)
    try:
        act = walk.Transfer(source, "held")
        try:
            guard = LossGuard(feed.io, act.engine)
            origin = clock()
            fault, late = rupture(feed, act, guard, poses, origin, mode)
        finally:
            act.engine.close()
    finally:
        feed.io.close()
    require(feed.io.failure == act.engine.failure == fault["reason"]
            and len(act.engine.track.path) == len(act.rows) == fault["repaired"],
            "wrong_retirement")
    decoder, packets = feed.io.live, feed.packets
    timing = walk.audit_clock(act.rows, origin, serial=True)
    del feed, guard, act
    walk.room()
    post = resume(source, poses, decoder, late)
    evidence = source.report()
    counts = evidence["counts"]
    require(counts["lost_original"] == 60 and counts["lost_parity"] == 1
            and not counts["lost_history"] and counts["controls"] == 6
            and counts["data_sent"] == packets+RESUMED*TOTAL
            and counts["checked_live"] == fault["repaired"]
            and evidence["captures"] == len(evidence["inspected"]) == 24
            and evidence["native_sha256"] == evidence["released_sha256"], "source_accounting")
    result = dict(mode=mode, synthetic=True, device=False, socket=False, authorized=False,
                  automatic_reconnect=False, fault=fault, resumed=post,
                  packets=counts["data_sent"], extra_stale_packets=2, decoder=dict(decoder.counts),
                  history_verified=evidence["captures"], native_sha256=evidence["native_sha256"],
                  prefix_timing=timing, peak_mib=walk.room())
    result["check"] = check(result)
    return result


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("mode", choices=("next", "timeout"))
    args = cli.parse_args()
    print(json.dumps(run(args.mode), allow_nan=False, sort_keys=True))
