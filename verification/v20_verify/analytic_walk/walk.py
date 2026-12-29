"""Exercise the real Python automatic session from decoded analytic frames.

No saved images, network, FPGA simulation or device. All admission stamps
are for the in-memory driver. The 90-period wait is a virtual history delay,
not an observation of the network or of any hardware.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from hashlib import sha256
import json
from time import perf_counter as clock, sleep

import psutil
from motion_rig import PROFILE, Projector, STEP, sequence, np
from geometry_v11.v20.auto_pose.timeline import LAG, CLOSE
from geometry_v11.v20.requested import Session
from geometry_v11.v20.trackproof import contract


def require(test, reason):
    if not test:
        raise ValueError(reason)


def room():
    info = psutil.Process().memory_info()
    size = getattr(info, "peak_wset", info.rss)/2**20
    require(size < 320 and psutil.virtual_memory().available > 2304*2**20, "memory_guard")
    return round(size, 1)


class History:
    """Keep only a requested 8+3 burst. No access to the future trajectory."""
    def __init__(self, offload=False):
        self.worker = ThreadPoolExecutor(1, "history") if offload else None
        self.digest = sha256()
        self.commands = []
        self.notice = None
        self.frames = []
        self.checks = []

    def authorize(self, generation, seq):
        require(self.notice is None and generation == len(self.commands)+1, "overlap")
        start = seq + LAG
        self.commands.append((generation, seq))
        self.notice = dict(first=start, generation=generation, last=start+7, fence=start-1)

    def offset(self, seq):
        return seq-self.notice["first"] if self.notice else -1

    def stage(self, engine, live, full):
        pos = self.offset(live.seq)
        if pos == 0:
            self.notice["arm_s"] = live.first_s
        if 0 <= pos < 11:
            engine.live_crc[live.seq] = live.crc
        if 0 <= pos < 8:
            require(full and len(self.frames) == pos, "bad_history")
            item = (self.worker.submit(self.checked, live.seq, live.crc, full)
                    if self.worker else self.checked(live.seq, live.crc, full))
            self.frames.append(item)
        return self.notice if pos == 0 else None

    def checked(self, seq, expected, item):
        # Submitted strictly after the associated pair on the same FIFO worker.
        if self.worker:
            require(item.done(), "reordered_history")
            item = item.result()
        require(item.seq == seq and contract.live_crc(item) == expected, "join_mismatch")
        return item

    def close(self):
        if self.worker:
            self.worker.shutdown(wait=True)
        self.frames.clear()

    def release(self, engine):
        require(len(self.frames) == 8, "short_history")
        if self.worker:
            require(all(k.done() for k in self.frames), "history_not_ready")
            self.frames = [k.result() for k in self.frames]
        for f in self.frames:
            self.digest.update(f.crc.to_bytes(4, "big"))
            engine.native_crc[f.seq] = f.crc
        arrival = clock()
        frames = [replace(f, first_s=arrival, complete_s=arrival) for f in self.frames]
        joined = len(frames)
        release = clock()
        frames = [replace(f, complete_s=release) for f in frames]
        record = dict(self.notice, join=dict(live=8, matched=joined, complete=1),
                      crc=[f.crc for f in frames], first_packet_s=arrival,
                      wire_end_s=arrival, seal_s=release, decoded_s=release,
                      released_s=release, observed_end_s=[arrival]*8)
        for f in frames:
            engine.still(f, record)
        self.checks.append(joined)
        self.frames.clear()
        self.notice = None


def describe(times):
    return np.round(np.percentile(times, [50, 95, 100]), 3).tolist() if times else None


def rates(times):
    n = len(times)
    # For a half-open window [s, s+T), a minimum can occur just after a
    # recorded event. Include left and right edge windows independently.
    stamps = np.asarray(times)-times[0]
    def low(duration):
        if stamps[-1] < duration:
            return None
        starts = stamps[stamps < stamps[-1]-duration]
        counts = (np.searchsorted(stamps, starts+duration, side="right")
                  - np.searchsorted(stamps, starts, side="right"))
        edges = (np.searchsorted(stamps, duration),
                 n - 1 - np.searchsorted(stamps, stamps[-1]-duration))
        return int(min(min(edges), min(counts, default=n)))
    return dict(deliveries=n, mean=round((n-1)/stamps[-1], 3),
                minimum_counts=[low(t) for t in (1., 5., 10.)],
                max_interval_ms=round(1000.*np.max(np.diff(stamps)), 2))


def run(mode, seed=811, *, overlap=False, hold=False, rebin=False, offload=False, staged=False,
        packed=False, paced=False, isolated_identity=False, camera_factory=Projector, audit_book=None):
    room()
    setup = clock()
    camera = camera_factory(seed)
    cached = 0
    if staged:
        cached = camera.templates(sequence(camera.left.angles,mode,overlap=overlap,hold=hold))
        room()
    setup_ms = round((clock()-setup)*1000,1)
    dispatch = History(offload)
    tag = f"analytic-pinhole-v1/{seed}/{mode}"
    if overlap or hold:
        tag += f"/{int(overlap)}/{int(hold)}"
    source = sha256(tag.encode()).hexdigest()
    engine = Session(PROFILE, camera.cam, source=source, grid_sha=sha256(b"identity").hexdigest(),
                     mode="extent", confirmed=True, same_support=True, fixed=False, native_crc={},
                     live_crc={}, authorize=dispatch.authorize, rebin=rebin, packed=packed,
                     isolated_identity=isolated_identity)
    if audit_book is not None:
        engine.actor = audit_book(engine.actor)
    times, projection, decision, states = [], [], [], []
    observed, lateness, finish_age = [], [], []
    stream = sha256()
    begin = clock()
    try:
        moves = sequence(camera.left.angles, mode, overlap=overlap, hold=hold)
        for seq, placement in enumerate(moves, 1):
            if seq % 16 == 0:
                room()
            # With pacing, generate one decoded pair during its exposure
            # period, strictly after processing the previous delivery.
            # No frame is fed to the solver before its wall-clock slot.
            due = begin+(seq-1+int(paced))*STEP
            if not paced and due > clock():
                sleep(max(0., due-clock()))
            start = clock()
            f, full = camera.capture(seq, placement, 0 <= dispatch.offset(seq) < 8,
                                     worker=dispatch.worker)
            rendered = clock()
            if paced and due > rendered:
                sleep(max(0.,due-clock()))
            stamp = clock()
            require(stamp>=due, "released_early")
            frame = replace(f, first_s=start, complete_s=stamp)
            stream.update(frame.crc.to_bytes(4, "big"))
            projection.append(1000.*(rendered-start))
            lateness.append(1000.*(stamp-due))
            arm = dispatch.stage(engine, frame, full)
            compatible, combined, prior, reason = engine.live(frame, arm)
            measured = engine.publishable(compatible, prior)
            joint = bool(measured and combined)
            finish = clock()
            decision.append(1000.*(finish-stamp))
            times.append(finish)
            finish_age.append(1000.*(finish-due))
            states.append((seq, measured, joint, reason))
            if dispatch.offset(seq) == CLOSE:
                dispatch.release(engine)
            for _ in engine.audit[len(observed):]:
                observed.append(seq)
            require(not engine.failure, engine.failure)
    finally:
        dispatch.close()
        engine.close()
    require(not engine.failure, engine.failure)
    result = {"source": {"stop": times[-1]}}
    engine.append_evidence(result, {})
    status = result["hands_free"]
    proof = status["tracking"] or {}
    report = engine.report or {}
    require(not status["authorized"] and not report.get("metric_authorized"), "bad_authority")
    events = status["session"]["events"]
    ready = [int(np.searchsorted(times, a["ready"]))+1 for a in engine.audit]
    permits = {p[0]:p[1:] for p in engine.track.permits}
    require(len(permits)==len(engine.track.permits)
            and {i for i,_,joint,_ in states if joint} == set(permits), "unused_permit")
    require(all(not flag or (report.get("accepted") and len(observed) == 3
                and seq >= max(ready[-1],observed[-1]) and
                permits[seq][1] <= min(permits[seq][2],times[seq-1]))
                for seq, _, flag, _ in states), "unwitnessed_joint")
    require(not any(row[1] for row in states[:18]+states[-14:]), "stale_overlay")
    require(not any(row[1] and not entry[2] for row, entry in zip(states, engine.log, strict=True)),
            "retired_pose")
    if mode != "turn":
        require(not any(row[2] for row in states), "false_joint")
    longest = streak = 0
    for _,_,selected,_ in states:
        streak = streak + 1 if selected else 0
        longest = max(longest,streak)
    intervals = np.diff(times)
    # Report the real elapsed time and both sides of the largest gap,
    # including non-solver work at a history hand-over.
    worst = [dict(seq=int(i+2),gap=round(1000*intervals[i],2),
                  source=round(projection[i+1],2),observer=round(decision[i+1],2),
                  late=round(finish_age[i+1],2)) for i in np.argsort(intervals)[-3:][::-1]]
    usage = report.get("identity_usage")
    used = (usage or {}).get("peak_bytes",0)
    parent_peak = room()
    total = round(parent_peak+used/2**20, 2)
    require(total < 320, "combined_memory_guard")
    return dict(analytic_only=True, firmware=False, device=False, display=False,
                isolated_identity=isolated_identity, identity_usage=usage, peak_sum_mib=total,
                mode=mode, seed=seed, live_digest=stream.hexdigest(), authorized=False,
                rebin=rebin, overlap=overlap, hold=hold,
                offload=offload, history_digest=dispatch.digest.hexdigest(),
                staged=staged, template_bytes=cached, synthetic_setup_ms=setup_ms,
                packed=packed, paced=paced, longest_joint=longest,
                delivery_lag_ms=describe(lateness), callback_lag_ms=describe(finish_age),
                replay_ms=round((times[-1]-begin)*1000.,2), worst_gaps_ms=worst,
                ready_by=ready, observed_by=observed, plan=report.get("detail",{}).get("frozen"),
                **rates(times), synthetic_input_ms=describe(projection),
                observer_ms=describe(decision), tracking_ms=describe([t[5] for t in engine.track.path]),
                commands=dispatch.commands, joins=dispatch.checks,
                stationary=[e["stationary"] for e in events], retired=[e["retired"] for e in events],
                retired_because=[e["why"] for e in events], motion_review_ms=status["report_ms"],
                tracked=len(engine.track.path),
                visit_reason=[a["reason"] for a in engine.audit],
                eligibility=[a["eligible"] for a in engine.audit],
                solved_late=status["solved_after_end"], queue=status["peak_queued"],
                motion_error=status["tracking_error"], continuity=proof.get("reason"),
                solver_ms=[round(a["add_ms"], 2) for a in engine.audit],
                admission_ms=[round(a["admission_ms"], 2) for a in engine.audit],
                joint_split_ms=[round(report.get(k, 0.),2) for k in
                                ("prepare_joint_ms", "check_joint_ms")],
                first_joint=next((i for i,_,j,_ in states if j), None),
                last_joint=next((i for i,_,j,_ in reversed(states) if j), None),
                joint_ms=engine.audit[-1]["solver_ms"] if engine.audit else None,
                decision=report.get("reason"), vetoes=report.get("detail", {}).get("vetoes"),
                overlays=sum(row[1] for row in states), joint=sum(row[2] for row in states),
                status_counts=dict(Counter(row[3] for row in states)), peak_mib=parent_peak)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("turn", "swap", "lost"), default="turn")
    parser.add_argument("--overlap", action="store_true", help="turn during history replay")
    parser.add_argument("--hold", action="store_true", help="allow a longer final dwell")
    parser.add_argument("--rebin", action="store_true", help="test refitted wall support")
    parser.add_argument("--offload", action="store_true", help="serialize history generation separately")
    parser.add_argument("--staged", action="store_true", help="cache clean synthetic patches before timing")
    parser.add_argument("--packed", action="store_true", help="prebuilt one-pass history extraction")
    parser.add_argument("--paced", action="store_true", help="generate in slot, dispatch at or after due time")
    parser.add_argument("--isolated-identity", action="store_true", help="one local holdout check via pipe")
    print(json.dumps(run(**vars(parser.parse_args())), indent=2))
