"""Reproduce a gap while the first 8-frame solve is running.

Only newly rendered synthetic images enter this test. The barrier starts
both arms immediately after verification. It permits a deterministic loss
while the old worker is live, without making the geometry artificially
slow. Timings are local CPU test observations, never board performance.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import threading
import time
import zlib
from unittest.mock import patch

from test_auto_v19 import Scene, Receiver, sample, verify, require, cv2, np
from geometry_v11.v19 import acquire, session, track_session, work_cut


def boundary_checks():
    # Never turn cancellation into a geometry failure and never rescue a
    # retired hypothesis by numerical fallback.
    stop = work_cut.StopWork()
    require(stop.request() and not stop.request(), "non-idempotent withdrawal")
    result = acquire.initialize(None,(),checkpoint=stop)
    require(result[:2]==(None,"withdrawn") and stop.stage=="queue", "queued job ran")
    entered, release = threading.Event(), threading.Event()

    def verify_late(*unused):
        entered.set()
        require(release.wait(5.), "expiry gate")
        return [], []

    with ThreadPoolExecutor(max_workers=1) as pool, patch.object(acquire,"verified",verify_late):
        stop = work_cut.StopWork()
        task = pool.submit(acquire.initialize,None,(),checkpoint=stop)
        try:
            require(entered.wait(5.), "no worker")
            stop.request()
        finally:
            release.set()
        require(task.result(timeout=3.)[:2]==(None,"withdrawn") and stop.stage=="verified",
                "running job crossed boundary")
        require(stop.observed >= stop.requested, "inverted stop clock")
    # A scan cut must never be treated as a rejected candidate followed by fallback.
    stop = work_cut.StopWork()
    stop.request()
    try:
        acquire.solve.shot(lambda: stop("side_fit"))
    except work_cut.Retired:
        pass
    else:
        raise AssertionError("solver swallowed withdrawal")
    print("PASS queued, running and fallback boundaries",flush=True)


def expired(scene, pre):
    arrived, release = threading.Event(), threading.Event()
    driver=Receiver(scene.cam,42)
    ctrl=session.Automatic(driver.geom)
    orig=acquire.verified
    def busy(*args):
        arrived.set()
        require(release.wait(5.), "expiry gate stuck")
        return orig(*args)
    try:
        with patch.object(acquire,"verified",busy):
            for k,p in enumerate(pre):
                ctrl.update(*driver.emit(p,k))
            require(arrived.wait(5.),"missing worker")
            ctrl.pending=replace(ctrl.pending,submitted=time.perf_counter()-2.25)
            ctrl._advance(time.perf_counter())
            require(ctrl.pending.stop.requested is not None,"did not signal expired worker")
            release.set()
            require(ctrl.job.result(timeout=6.)[:2]==(None,"withdrawn"),"expired job completed")
            ctrl._advance(time.perf_counter())
            require(ctrl.live is None and ctrl.job is None and ctrl.retry==0 and
                    ctrl.reasons["expired_worker"]==1 and ctrl.stats["withdrawal_observed"]==1 and
                    not ctrl.warmup,"bad expired accounting")
    finally:
        release.set()
        ctrl.close()
    print("PASS expiry accounted without a retry penalty",flush=True)


def handoff(scene, pre, post, cut, rate=42):
    # The old worker has verified a complete burst. The following packet
    # is lost. The new segment starts in a fresh ring, never a mixed one.
    gate, resume = threading.Event(), threading.Event()
    times={}
    driver = Receiver(scene.cam,rate)
    ctrl = track_session.Automatic(driver.geom, refinement="refine",temporal_guard=True)
    original = acquire.initialize
    serial = 0

    def intercept(*args,**kw):
        nonlocal serial
        serial += 1
        if serial!=1:
            times["new_started"]=time.perf_counter()
            return original(*args,**kw)
        local=kw["checkpoint"]
        def boundary(stage):
            if stage=="verified":
                gate.set()
                require(resume.wait(8.),"handoff gate")
            if cut:
                local(stage)
        kw["checkpoint"]=boundary
        try:
            return original(*args,**kw)
        finally:
            times["old_finished"]=time.perf_counter()

    try:
        with patch.object(acquire,"initialize",intercept):
            for k,p in enumerate(pre):
                ctrl.update(*driver.emit(p,k))
            require(gate.wait(5.) and ctrl.job is not None,"missing first candidate")
            first=ctrl.job
            driver.ring.clear()
            states=Counter()
            timestamps=[]
            # No catch-up burst: the next exposure is at least one frame
            # after the preceding one, even if the PC was descheduled.
            period=driver.ticks/27_000_000.
            for j,payload in enumerate(post,1):
                if timestamps:
                    goal=timestamps[-1]+period
                    time.sleep(max(0.,goal-time.perf_counter()))
                timestamps.append(time.perf_counter())
                args=driver.emit(payload,j+8,segment=2)
                if j==1:
                    times["cut"]=time.perf_counter()
                if j==8:
                    times["ready"]=args[0][-1]["seconds"]
                result=ctrl.update(*args)
                if j==1:
                    require(ctrl.pending is not None and ctrl.pending.stop.requested is not None,
                            "no reset after loss")
                    resume.set()
                states[result["state"]]+=1
                if result["state"]=="live":
                    verify(result,args,("live",))
                    require(j>=10 and result["initial"]>=16 and ctrl.stats["seeds"]==1 and
                            result["frame"]==j+8 and len(ctrl.anchors)==8, "early or stale geometry")
                    require(not ctrl.anchors.intersection({zlib.crc32(p) for p in pre}),
                            "old anchor survived")
                    times["published"]=time.perf_counter()
                    break
                require("box" not in result and "pose" not in result, "stale box in non-live output")
            else:
                raise AssertionError(("no live result",states,ctrl.stats,ctrl.reason,ctrl.reasons))
            old=first.result(timeout=4.)
            require((old[:2]==(None,"withdrawn") if cut else old[0] is not None) and
                    ctrl.stats["orphaned"]==1 and ctrl.stats["withdrawal_observed"]==int(cut) and
                    ctrl.stats["attempts"]==2 and serial==2,"cut or race not covered")
            def elapsed(a,b):
                return round(1000.*(times[b]-times[a]),3)
            row=dict(cut=cut, rate=rate,old_remaining_ms=elapsed("cut","old_finished"),
                     ready_to_start_ms=elapsed("ready","new_started"),
                     new_segment_to_live_ms=elapsed("cut","published"),ordinal=j,states=dict(states))
            print("PASS synthetic",row,flush=True)
            return row
    finally:
        resume.set()
        ctrl.close()


def run(pairs):
    cv2.setNumThreads(1)
    boundary_checks()
    scene=Scene()
    old=scene.render()
    moved=scene.render(5)
    before=[sample(old,k) for k in range(8)]
    expired(scene,before)
    after=[sample(moved,k+9) for k in range(90)]
    rows=[]
    for trial in range(pairs):
        for cut in ((False,True) if trial%2==0 else (True,False)):
            rows.append(handoff(scene,before,after,cut))
    for cut in (False,True):
        data=[r for r in rows if r["cut"]==cut]
        print("MEDIAN synthetic only","cut" if cut else "finish",
              {k:round(float(np.median([r[k] for r in data])),3)
               for k in ("old_remaining_ms","ready_to_start_ms","new_segment_to_live_ms","ordinal")})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pairs",type=int,choices=range(1,9),default=1)
    run(p.parse_args().pairs)
