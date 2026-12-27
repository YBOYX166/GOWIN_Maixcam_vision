"""Run four episodes through ONE decoded camera, with no scenario signal to Series.

Same optical rig, continuous sequence, ticks, texture sensor noise and CRCs.
Use the planned path only in the source and *after* close for grading.
No hardware, display, external observations or image files.
"""
from dataclasses import replace
from hashlib import sha256
import json
from time import perf_counter as now, sleep

from motion_rig import Projector, sequence, PROFILE, STEP, np
from walk import History, CLOSE, rates, require, room
from qualify import BASES, SHORT
from geometry_v11.v20.requested.series import Series, CLEAR

STREAM = "790fab8fe61998a39c7008c6ea0edef64b668cfc89a6eea21f5c507a577a9277"
HISTORY = "5ea134eb8c057ac7fb63853410976da32ec1cda8a66e8a7b889ea0a0e04068a2"


class Sender(History):
    def __init__(self):
        super().__init__(offload=True)
        self.epoch = 0
        self.requests = []

    def issue(self, epoch, visit, seq):
        if epoch != self.epoch:
            require(epoch==self.epoch+1 and self.notice is None and not self.frames, "late_history")
            self.epoch = epoch
            self.commands.clear()
        super().authorize(visit,seq)
        self.notice["epoch"] = epoch
        self.requests.append((epoch,visit,seq))


def grade(rows, reports, sender, timeline, digests, starts):
    require(len(rows)==2100 and sender.checks==[8]*12 and len(sender.requests)==12,
            "incomplete_delivery")
    require(len(reports)==5 and not reports[-1]["requests"] and
            not reports[-1]["joint"],"missing_final_idle")
    require(len({r["plan"] for r in reports if r["plan"]})==4,"stale_or_missing_plan")
    require((digests[0],digests[1])==BASES["turn"] and reports[0]["plan"]==SHORT,
            "different_reference")
    require(digests[2:]==(STREAM,HISTORY),"changed_exposures")
    last, waits, claims = 0,[],[]
    for j,r in enumerate(reports,1):
        require(r["epoch"]==j and r["first"]==last+1
                and r["observed"]==r["tracked"]==r["last"]-last and not r["failure"]
                and not r["metric_authorized"], "frame_or_epoch_loss")
        section = rows[last:r["last"]]
        require(all(q.epoch==j for q in section) and r["joint"]==sum(q.joint for q in section),
                "misbound_permit")
        last = r["last"]
        if j==5:
            continue
        require(r["joined"]==len(r["requests"])==3 and
                [(j,k+1,v) for k,v in enumerate(r["requests"])]==sender.requests[3*j-3:3*j],
                "visit_mismatch")
        # 18 leading empty frames and 14 trailing empty frames belong to
        # the synthetic path. Series sees only the incoming camera stream.
        a,b = starts[j-1],starts[j]
        path = rows[a:b]
        require(not any(x.single or x.joint for x in path[:18]+path[-14:]),"stale_box")
        require(0 <= r["last"]-(b-14+CLEAR) <= 18+14-CLEAR,
                "premature_or_missed_release")
        require(r["retired"][-1]==b-13, "delayed_revocation")
        first_request = r["requests"][0]
        require(a+27 <= first_request <= a+35, "first_request_latency")
        waits.append(round(1000*(timeline[first_request-1]-timeline[a+18]),2))
        if j in (1,4):
            require(r["decision"]=="ok" and r["motion"]=="consistent_visible_motion_only"
                    and r["joint"]>=10, "missing_valid_return")
            claims.append(round(1000*(timeline[next(k for k in range(a,b) if rows[k].joint)]
                                      -timeline[r["requests"][-1]-1]),2))
        if j==2:
            require(r["decision"]=="unlinked_prints" and r["motion"]=="lost_bidirectional_flow"
                    and not r["joint"],"mislinked_item")
        if j==3:
            require(r["decision"]=="ok" and r["motion"]=="no_foreground"
                    and not r["joint"] and r["retired"][1]==a+221,"lost_not_blocked")
    require(last==len(rows) and all(n==r.seq for n,r in enumerate(rows,1)), "cut")
    return waits,claims


def run():
    camera = Projector(811)
    frames,starts = [],[0]
    for mode in ("turn","swap","lost","turn"):
        frames.extend(sequence(camera.left.angles,mode,overlap=True,hold=mode!="turn"))
        starts.append(len(frames))
    templates = camera.templates(frames)
    room()
    sender = Sender()
    series = Series(PROFILE,camera.cam,source=sha256(b"continual-811/one-sensor/v1").hexdigest(),
                    grid_sha=sha256(b"identity").hexdigest(),authorize=sender.issue,
                    confirmed=True,same_support=True,packed=True)
    clock,rows = [],[]
    live = sha256()
    baseline = None
    start = now()
    try:
        for seq, exposure in enumerate(frames,1):
            if seq%16==0:
                room()
            begin = now()
            image,still = camera.capture(seq, exposure, 0<=sender.offset(seq)<8,worker=sender.worker)
            due = start+seq*STEP
            if due>now():
                sleep(max(0.,due-now()))
            stamp = now()
            require(stamp>=due, "early_exposure")
            f = replace(image,first_s=begin,complete_s=stamp)
            live.update(f.crc.to_bytes(4,"big"))
            arm = sender.stage(series,f,still)
            state = series.live(f,arm)
            rows.append(state)
            clock.append(now())
            if sender.offset(seq)==CLOSE:
                sender.release(series)
            if seq==474:
                baseline = (live.hexdigest(),sender.digest.hexdigest())
    finally:
        sender.close()
        series.close()
    episodes = list(series.records)
    require(not series.failure,series.failure)
    receipts = (*baseline,live.hexdigest(),sender.digest.hexdigest())
    summary = dict(analytic_only=True,authorized=False,firmware=False,device=False,display=False,
                   **rates(clock),rounds=episodes,live=receipts[-2],history=receipts[-1],
                   template_bytes=templates,peak_mib=room())
    print(json.dumps(summary,allow_nan=False,separators=(",",":")),flush=True)
    delays,solved = grade(rows,episodes,sender,clock,receipts,starts)
    print(json.dumps(dict(structure=True,first_visible_to_request_ms=delays,
                          third_request_to_joint_ms=solved,
                          callback_rate=bool(summary["mean"]>=40 and all(a>=b for a,b in
                             zip(summary["minimum_counts"],[40,200,400],strict=True))))))


if __name__=="__main__":
    run()
