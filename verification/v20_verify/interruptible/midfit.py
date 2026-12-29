"""A single missing LIVE while the first three-view fit is in progress.

Analytic camera 811, paced on the real host clock. Only the angle worker
pauses at a test barrier. The producer never waits for the fitter. Both
modes release this barrier after the same loss callback. The fixed empty
interval deliberately makes the next physical opportunity independent of
drain latency. Report that latency separately from the next permit.

No board, packets, saved images, browser, physical accuracy or authority.
"""
from argparse import ArgumentParser
from dataclasses import replace
import gc
from hashlib import sha256
import json
from pathlib import Path
import sys
from threading import Event
from time import perf_counter as now, sleep

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analytic_walk"))
from rejoin import Local, Reacquire, PROFILE, STEP, sequence, rates, require
from walk import room as budget
from packed_camera import ProjectedPayload, scheduling
from qualify import BASES
from geometry_v11.v20.auto_pose import WAIT
from geometry_v11.v20.auto_pose.timeline import LAG, CLOSE, DRAIN
from geometry_v11.v20.requested.book import CaptureBook


DROP = 440
REVOKE = DROP + 1
EMPTY = 72
SYNC = 5


class Probe:
    """Store timestamps and labels, never a Future, worker or image."""
    def __init__(self, control):
        self.control = control
        self.entered = Event()
        self.release = Event()
        self.count = self.ignored = 0
        self.started = self.paused = self.released = self.resumed = None
        self.ended = self.error = self.cause = None

    def complete(self, future):
        self.ended = now()
        if future.cancelled():
            self.error = "never_started"
            return
        error = future.exception()
        self.error = str(error)[:96]
        self.cause = type(error.__cause__).__name__ if error is not None else None


class PausedBook(CaptureBook):
    """Test instrumentation is confined to the FIRST session's own book."""
    def __init__(self, old, probe):
        super().__init__(old.profile, old.cam, source=old.header["source"],
                         grid_sha=old.header["grid_sha"], fast=True, rebin=True,
                         packed=old.packed, isolated_identity=old.isolated_identity)
        require(self.header == old.header and self.engine is old.engine and old.rebin
                and not old.visits and not old.windows, "changed_binding")
        self.probe = probe

    def solve(self, *args, **options):
        p = self.probe
        require(p.started is None and len(self.visits) == 3
                and all(ok for _, ok in self.windows), "not_three_verified_stops")
        p.started = now()
        return super().solve(*args, **options)

    def _checkpoint(self):
        p = self.probe
        if p.started is not None:
            p.count += 1
            if p.count == SYNC:
                # freeze entry, solve entry, residual, Jacobian, next residual.
                # Only the numerical worker waits. The independent continuity
                # thread and all LIVE processing continue as scheduled.
                p.paused = now()
                p.entered.set()
                if not p.release.wait(6.):
                    raise RuntimeError("worker_barrier_timeout")
                p.resumed = now()
                require(self.abort == "loss_revoked" and self._withdrawn.is_set(),
                        "released_before_withdrawal")
            if p.control and p.resumed is not None and self.abort == "loss_revoked":
                # Counterfactual: keep the same kernel and initial state, omit
                # just the new cooperative exits. Book's original guarded
                # commit is mandatory and will still refuse this old job.
                p.ignored += 1
                return
        super()._checkpoint()


class Source(Local):
    def __init__(self):
        super().__init__()
        self.issued = {}
        self.arrivals = []
        self.old_history = None

    def issue(self, epoch, visit, seq):
        super().issue(epoch, visit, seq)
        self.issued[seq] = now()

    def release(self, engine):
        first, epoch = self.notice["first"], self.notice["epoch"]
        super().release(engine)
        self.arrivals.append((epoch, first))
        if epoch == 1 and len(self.arrivals) == 3:
            self.old_history = self.digest.hexdigest()
            session = engine.active
            require([a["visit"] for a in session.audit] == [1, 2]
                    and all(a["eligible"] for a in session.audit)
                    and session.future is not None, "incomplete_old_fit")
            session.future.add_done_callback(session.actor.probe.complete)


def duration(a, b):
    return round(1000.*(b-a), 3)


def fresh_joint(session, firsts):
    """Verify the permit's complete 8+3 lineage against this round's receipts."""
    report = session.report
    book = session.actor
    require(type(book) is CaptureBook and not book.abort and report["accepted"]
            and not report["metric_authorized"] and not report["identity_verified"]
            and not report["detail"]["vetoes"] and session.screen is not None,
            "wrong_new_result")
    proof = report["evidence"]
    require(len(book.visits) == 3 and proof["source"] == book.header["source"]
            and proof["plan"] == report["detail"]["frozen"]
            and proof["visit_sha"] == [v[3]["visit_sha"] for v in book.visits],
            "unbound_new_result")
    for i, (row, start) in enumerate(zip(book.visits, firsts, strict=True), 1):
        receipt = row[0]
        require(receipt.generation == i and start >= session.first_seq
                and [m.seq for m in receipt.stamps] == list(range(start, start+11))
                and all(m.segment == 1 for m in receipt.stamps)
                and receipt.evidence["native_crc"] ==
                    [session.native_crc[start+j] for j in range(8)]
                and receipt.evidence["live_crc"] ==
                    [session.live_crc[start+j] for j in range(11)], "spliced_visit")


def grade(out, probe, rows, times, issued, target):
    total = out["exposures"]
    require(list(rows) == [n for n in range(1, total+1) if n != DROP]
            and out["deliveries"] == total-1, "extra_missing_frame")
    require(out["old_history"] == BASES["turn"][1] and out["joined"] == [8]*6
            and out["drops"] == [(1, 0)], "history_admission")
    old, new, idle = out["rounds"]
    change, = out["losses"]
    require([r["epoch"] for r in out["rounds"]] == [1, 2, 3]
            and all(r["tracked"] == r["observed"] == r["last"]-r["first"]+1
                    and not r["metric_authorized"] for r in out["rounds"]), "missing_track")
    require(old["first"] == 1 and old["last"] == DROP-1
            and old["requests"] == [27, 147, 271] and old["joined"] == 2
            and old["failure"] == "loss_revoked" and old["plan"] is None
            and not old["joint"] and not any(s.joint for s in rows.values() if s.epoch == 1),
            "old_result_leak")
    restart = new["first"]
    require(change == dict(epoch=1, last=DROP-1, revoked=REVOKE, lost=1,
                           wait=271+LAG+CLOSE+DRAIN, restart=restart)
            and REVOKE < restart <= target and rows[REVOKE].reason == "loss_revoked"
            and all(rows[n].reason in ("draining_old_fit", "draining_old_history")
                    for n in range(REVOKE+1, restart)), "restart_protocol")
    require(probe.started <= probe.paused < times[REVOKE] <= probe.released
            <= probe.resumed <= probe.ended <= times[restart] and probe.error == "cancelled",
            "old_task_not_drained")
    if probe.control:
        require(probe.count > SYNC and probe.ignored == probe.count-SYNC+1
                and probe.cause == "Rejected", "control_did_not_reach_guard")
    else:
        require(probe.count == SYNC and not probe.ignored and probe.cause == "RuntimeError",
                "cooperative_exit_missing")
    requests = new["requests"]
    require(len(requests) == new["joined"] == 3 and not new["failure"]
            and requests[0] >= max(change["wait"], target+WAIT-1, restart+WAIT-1)
            and new["decision"] == "ok" and new["motion"] == "consistent_visible_motion_only"
            and new["plan"] and new["joint"] >= 10, "missing_fresh_joint")
    commands = [(r["epoch"], i, n) for r in (old, new)
                for i, n in enumerate(r["requests"], 1)]
    require(out["commands"] == commands
            and out["arrivals"] == [(e, n+LAG) for e, _, n in commands], "wrong_history")
    first = next(n for n, s in rows.items() if s.epoch == 2 and s.joint)
    require(first > requests[-1]+LAG+CLOSE
            and sum(s.joint for s in rows.values()) == new["joint"]
            and not any(s.single or s.joint for n, s in rows.items()
                        if REVOKE <= n <= requests[0]+LAG+CLOSE), "early_or_wrong_permit")
    require(not idle["requests"] and not idle["failure"] and not idle["joint"]
            and new["retired"][-1] == out["empty_from"]
            and not any(s.single or s.joint for n, s in rows.items() if n >= out["empty_from"]),
            "stale_at_removal")
    t = times[REVOKE]
    return dict(fit_checkpoint=SYNC, checkpoints=probe.count, ignored=probe.ignored,
                cause=probe.cause, artificial_hold_ms=duration(probe.paused, probe.resumed),
                release_to_done_ms=duration(probe.released, probe.ended),
                revoke_to_done_ms=duration(t, probe.ended),
                revoke_to_restart_ms=duration(t, times[restart]),
                revoke_to_target_ms=duration(t, times[target]),
                revoke_to_request_ms=duration(t, issued[requests[0]]),
                revoke_to_joint_ms=duration(t, times[first]), first_joint=first,
                third_request_to_joint_ms=duration(issued[requests[-1]], times[first]))


def run(mode):
    budget()
    cam = ProjectedPayload(811)
    full = list(sequence(cam.left.angles, "turn", overlap=True, hold=True))
    # #441 still depicts the old pose. The next episode has its own 18
    # leading empty exposures. Add a tail so the final idle epoch is seen.
    scenes = full[:REVOKE] + [(None, 0)]*EMPTY + full + [(None, 0)]*12
    target = REVOKE + EMPTY + 19
    empty = REVOKE + EMPTY + len(full) - 13
    cam.templates(scenes)
    budget()
    source = Source()
    engine = Reacquire(PROFILE, cam.cam, source=sha256(b"midfit/811/v1").hexdigest(),
                       grid_sha=sha256(b"identity").hexdigest(), authorize=source.issue,
                       detach=source.detach, confirmed=True, same_support=True, packed=True)
    probe = Probe(mode == "control")
    rows, times, deadlines = {}, {}, []
    live, camera = sha256(), sha256()
    segment, checked = 0, False
    try:
        engine.active.actor = PausedBook(engine.active.actor, probe)
        start = now()
        for seq, pose in enumerate(scenes, 1):
            if seq % 16 == 0:
                budget()
            begin = now()
            image, pair = cam.capture(seq, pose, seq != DROP and 0 <= source.offset(seq) < 8,
                                      worker=source.worker, segment=segment)
            due = start + seq*STEP
            if due > now():
                sleep(max(0., due-now()))
            stamp = now()
            require(stamp >= due, "early_exposure")
            key = seq.to_bytes(4, "big")+image.crc.to_bytes(4, "big")
            camera.update(key)
            if seq == DROP:
                require(probe.entered.is_set() and engine.active.future.running()
                        and not probe.release.is_set() and engine.epoch == 1,
                        "fixed_loss_missed_barrier")
                segment += 1
                continue
            f = replace(image, first_s=begin, complete_s=stamp)
            live.update(key)
            result = engine.live(f, stage=lambda e, x: source.stage(e, x, pair))
            finish = now()
            require(result.seq == seq and seq not in rows, "callback_order")
            if seq == REVOKE:
                old = engine.active
                require(result.reason == "loss_revoked" and engine.draining and old.failure
                        == old.actor.abort == "loss_revoked" and old.future.running()
                        and not old.actor.visits and not old.actor.windows and old.actor.outcome is None
                        and old.screen is None and old.report is None and old.armed is None
                        and not result.joint and not result.single, "missing_revoke")
                del old
                probe.released = now()
                probe.release.set()
            rows[seq], times[seq] = result, finish
            deadlines.append((seq, (stamp-due)*1000., (finish-due)*1000., (finish-stamp)*1000.))
            if result.single or result.joint:
                s = engine.active
                require(not engine.draining and s.last is f and s.screen is not None
                        and s.timeline.latest == s.audit[-1]["visit"] and s.audit[-1]["eligible"]
                        and s.audit[-1]["first"] >= s.first_seq and s.audit[-1]["ready"] <= finish,
                        "stale_candidate")
                if result.joint:
                    permit = s.track.permits[-1]
                    require(result.epoch == 2 and permit[0] == seq
                            and permit[2] <= min(permit[3], finish), "wrong_motion_permit")
                    if not checked:
                        fresh_joint(s, [a for e, a in source.arrivals if e == 2])
                        checked = True
                del s
            if source.offset(seq) == CLOSE:
                source.release(engine)
    finally:
        probe.release.set()
        try:
            source.close()
        finally:
            engine.close()
    require(not engine.failure and checked, engine.failure or "unverified_new_joint")
    out = dict(mode=mode, analytic_only=True, device=False, display=False, authorized=False,
               seed=811, exposures=len(scenes), missing=[DROP], revoke=REVOKE,
               fixed_reentry=target, empty_from=empty, artificial_worker_barrier=True,
               revoke_callback_ms=round(next(v[3] for v in deadlines if v[0] == REVOKE), 3),
               live=live.hexdigest(), camera=camera.hexdigest(), history=source.digest.hexdigest(),
               old_history=source.old_history, arrivals=source.arrivals, commands=source.requests,
               joined=source.checks, drops=source.drops, rounds=list(engine.records),
               losses=list(engine.losses), payload=scheduling(cam, deadlines, [DROP]),
               peak_process_mib=budget(), **rates(list(times.values())))
    out["recovery"] = grade(out, probe, rows, times, source.issued, target)
    return out


def compare(results):
    a, b = results["cooperative"], results["control"]
    for key in ("camera", "live", "history", "old_history", "commands", "arrivals", "joined",
                "exposures", "deliveries", "missing", "fixed_reentry"):
        require(a[key] == b[key], "mismatched_"+key)
    require(a["rounds"][1]["plan"] == b["rounds"][1]["plan"], "changed_new_plan")
    fields = ("revoke_to_done_ms", "revoke_to_restart_ms", "revoke_to_request_ms",
              "revoke_to_joint_ms")
    return dict(structure=True, same_input_history_and_new_plan=True,
                control_minus_cooperative_ms={k: round(b["recovery"][k]-a["recovery"][k], 3)
                                              for k in fields},
                minimum_counts={k: v["minimum_counts"] for k, v in results.items()},
                fixed_empty_interval=True, measured_display=False)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", nargs="?", default="both", choices=("both", "cooperative", "control"))
    parser.add_argument("--control-first", action="store_true")
    args = parser.parse_args()
    order = ["control", "cooperative"] if args.control_first else ["cooperative", "control"]
    results = {}
    for name in (order if args.mode == "both" else [args.mode]):
        gc.collect()  # only between complete runs, never on the LIVE path
        results[name] = run(name)
        print(json.dumps(results[name], allow_nan=False, separators=(",", ":")), flush=True)
    if len(results) == 2:
        print("CHECK", json.dumps(compare(results), allow_nan=False), flush=True)
