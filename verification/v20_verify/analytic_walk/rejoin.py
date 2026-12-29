"""Two known missing LIVE frames at the decoded-frame boundary.

No network, browser or board. Never fill the holes. A persistent analytic
camera follows the same three angles, turns back and tries them again.
The solver only sees complete arrivals, never the future loss schedule.
"""
from dataclasses import replace
from hashlib import sha256
import json
from time import perf_counter as now, sleep

from motion_rig import Projector, sequence, PROFILE, STEP
from walk import CLOSE, rates, require, room, psutil
from handoff import Sender
from geometry_v11.v20.requested.reacquire import Drain, Reacquire


LOST = (539,557)
LIVE = "f50e012277ff73e821b2ad7fb7e338c4497816846c743683b659e0fad5bbd31e"
HISTORY = "d845eabaca32a0f1b41b67ca7ffcc52f107a5367b44bfbd8743c9a559d753f99"


class Local(Sender):
    def __init__(self):
        super().__init__()
        self.drops = []
        self.last = 0

    def detach(self, epoch, through):
        # Only the local source has this ability. No hardware acknowledgement
        # is inferred from the sequence gap or from a reset of the receiver.
        if self.epoch+1 == epoch and self.notice is None and not self.frames:
            # A gap can also occur before the first command.
            self.epoch = epoch
            self.commands.clear()
        require(self.epoch == epoch and self.last == through, "wrong_sender")
        retired, self.frames = self.frames, []
        self.drops.append((epoch,len(retired)))
        self.notice = None
        token = Drain(self.epoch, len(self.commands), self.last, not self.frames)

        def drain():
            # Ordered behind all queued validations, including the eye
            # producer for the exposure that announced the loss.
            for item in retired:
                require(item.done(), "worker_reordered")
                item.result()
            retired.clear()
            return token
        return self.worker.submit(drain)

    def stage(self, engine, live, full):
        self.last = live.seq
        return super().stage(engine, live, full)


def trajectory(angles):
    poses = list(sequence(angles,"turn",overlap=True,hold=True))
    # Reverse the two 30-frame arcs without an intermediate stop. No
    # cleared table until after the original three angles are repeated.
    return poses[:-14]+poses[232:262][::-1]+poses[110:140][::-1]+poses[18:]


def grade(out, rows, times):
    require(out["missing"]==list(LOST) and out["deliveries"]==out["exposures"]-len(LOST),
            "unintended_loss")
    require(out["live"]==LIVE and out["history"]==HISTORY, "different_arrivals")
    a,b,c,d = out["rounds"]
    one,two = out["losses"]
    require([s["epoch"] for s in out["rounds"]]==[1,2,3,4]
            and all(not s["metric_authorized"] for s in out["rounds"]), "wrong_epoch")
    for episode in (a,b):
        require(episode["failure"]=="loss_revoked","not_revoked")
    require(len(a["requests"])==3 and a["joined"]==3 and len(b["requests"])==1
            and not b["joined"] and not b["joint"], "old_fit")
    require(all(r["tracked"]==r["observed"] for r in out["rounds"]), "missing_tracking")
    require(out["drops"][0]==(1,0) and out["drops"][1][0]==2
            and 0 < out["drops"][1][1] < 8, "no_partial_test")
    require(out["joined_history"]==[8]*6,"spliced_history")
    require(c["decision"]=="ok" and not c["failure"] and c["motion"]=="consistent_visible_motion_only"
            and c["joined"]==3 and not d["requests"] and not d["failure"], "no_new_plan")
    require(a["joint"] and rows[LOST[0]-1].joint, "no_visible_before_loss")
    require(c["joint"]>=10, "no_reacquisition")
    for event, prior, after in ((one,a,b),(two,b,c)):
        seq = event["revoked"]
        require(seq-1 in LOST and event["lost"]==1 and event["last"]==seq-2
                and prior["last"]==seq-2 and rows[seq].reason=="loss_revoked"
                and event["restart"]==after["first"]>seq, "bad_revocation")
        require(after["requests"][0]>=max(event["wait"],after["first"]+8),
                "early_command")
        require(all(not x.single and not x.joint for n,x in rows.items()
                    if seq<=n<=after["requests"][0]),"receipt_leak")
    need = c["requests"][-1]
    new_read = next(n for n,x in rows.items() if x.epoch==3 and (x.single or x.joint))
    new_joint = next(n for n,x in rows.items() if x.epoch==3 and x.joint)
    require(new_read>c["requests"][0]+CLOSE and new_joint>need+CLOSE, "late_result_leak")
    require(c["retired"][-1]==out["exposures"]-13
            and not any(x.joint or x.single for x in list(rows.values())[-14:]),"old_at_end")
    def ms(n, m):
        return round(1000*(times[m]-times[n]),2)
    return dict(structure=True,first_restart_request_ms=ms(one["revoked"],b["requests"][0]),
                in_flight_restart_request_ms=ms(two["revoked"],c["requests"][0]),
                first_visible=new_read,first_joint=new_joint,
                visible_after_second_gap_ms=ms(two["revoked"],new_read),
                joint_after_second_gap_ms=ms(two["revoked"],new_joint),
                last_request_to_joint_ms=ms(need,new_joint))


def budget():
    require(psutil.virtual_memory().available>3200*2**20, "low_memory")
    return room()


def run(*, observer=None, payload=False):
    budget()
    if payload:
        # The decoded-frame baseline stays the default. This optional run
        # starts from reassembled LIVE bytes and instruments the selector.
        from packed_camera import ProjectedPayload
        from geometry_v11.v20.live_relief.pending import Watched
        cam = ProjectedPayload(811)
        session = Watched
    else:
        cam = Projector(811)
        session = Reacquire
    scenes = trajectory(cam.left.angles)
    cam.templates(scenes)
    budget()
    source = Local()
    engine = session(PROFILE,cam.cam,source=sha256(b"one-camera-two-drops/v1").hexdigest(),
                       grid_sha=sha256(b"identity").hexdigest(), authorize=source.issue,
                       detach=source.detach, confirmed=True,same_support=True,packed=True)
    rows, times, segment, live = {}, {}, 0, sha256()
    latency = []
    deadlines = []
    start = now()
    try:
        for seq, pose in enumerate(scenes,1):
            if not seq%16:
                budget()
            begin = now()
            img, pair = cam.capture(seq, pose, seq not in LOST and 0<=source.offset(seq)<8,
                                    worker=source.worker, segment=segment)
            due = start+seq*STEP
            if due>now():
                sleep(max(0.,due-now()))
            stamp = now()
            require(stamp>=due, "early")
            if seq in LOST:
                segment += 1
                continue
            f = replace(img,first_s=begin,complete_s=stamp)
            live.update(f.seq.to_bytes(4,"big")+f.crc.to_bytes(4,"big"))
            result = engine.live(f,stage=lambda e,x: source.stage(e,x,pair))
            require(result.seq==seq and seq not in rows,"sequence")
            if observer is not None:
                # Include all surface processing in the measured callback.
                observer(engine,result,f)
            rows[seq] = result
            times[seq] = now()
            if payload:
                deadlines.append((seq,1e3*(stamp-due),1e3*(times[seq]-due),1e3*(times[seq]-stamp)))
            if result.reason=="loss_revoked":
                latency.append(round((times[seq]-stamp)*1000,3))
            if source.offset(seq)==CLOSE:
                source.release(engine)
    finally:
        source.close()
        engine.close()
    require(not engine.failure,engine.failure)
    out = dict(analytic_only=True,authorized=False,device=False,display=False,
               exposures=len(scenes),missing=[i for i in range(1,len(scenes)+1) if i not in rows],
               rounds=list(engine.records),losses=list(engine.losses),
               drops=source.drops,joined_history=source.checks,
               revoke_callback_ms=latency,live=live.hexdigest(),history=source.digest.hexdigest(),
               peak_mib=budget(),**rates(list(times.values())))
    if payload:
        from packed_camera import scheduling
        out["payload"] = scheduling(cam,deadlines,LOST)
    print(json.dumps(out,separators=(",",":"),allow_nan=False),flush=True)
    print(json.dumps(grade(out,rows,times),allow_nan=False),flush=True)
    return out, rows, times


if __name__=="__main__":
    run()
