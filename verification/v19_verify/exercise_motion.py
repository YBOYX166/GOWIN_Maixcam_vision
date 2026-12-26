"""End-to-end analytic control, including an isolated in-memory UI test.

No camera, UDP input, actual measurements or images on disk. The local test
listener accepts only its private headless child. Production JS rejects the
'generated' source. This harness rebinds only the input class and source names
in the test process and disables every mutation, inspection and archive API.
Do not use it to claim camera, physical-network or physical-panel performance.
"""
from contextlib import contextmanager
import json
import os
import secrets
import subprocess
from threading import Event, Thread
import time
from urllib.parse import urlsplit

from dev_roll import DRIVER, np, require, save, summary
from exercise_chain import Fixture, rays, TestPanel, Stream, Profile, PERIOD, SCHEDULE, generated_records
from geometry_v11.studio import server
from geometry_v11.v19.throughput import distinct


class SimPanel(TestPanel):
    def publish(self,value):
        super().publish(value)
        Stream.publish(self,value)

    def head(self,*args,**kwargs):
        info,raw=Stream.head(self,*args,**kwargs)
        return (dict(info,origin="generated") if info is not None else info),raw


class SimWeb(server.Web):
    def do_GET(self):
        if not self.same_origin() or self.headers.get_all("X-Generated-Only",[])!=[self.server.test_key]:
            return self.reply(403,"text/plain")
        url=urlsplit(self.path).path
        if url=="/about" and self.authorized():
            return self.send(dict(name="Synthetic-Motion-Test",physical=False,simulated=True,
                                  catalog=False,motion=False))
        if url=="/source-done" and self.authorized():
            return self.send(dict(done=self.server.source_done.is_set()))
        if url not in self.server.assets and url not in ("/live","/bench-clock","/favicon.ico"):
            return self.reply(404,"text/plain")
        return super().do_GET()

    def do_POST(self):
        return self.reply(403,"text/plain")


@contextmanager
def fixture_browser(pipe, count):
    with server.Server(pipe,None,None,port=0) as srv:
        srv.RequestHandlerClass=SimWeb
        srv.test_key=secrets.token_hex(24)
        srv.source_done=Event()
        for name in ("/studio.js","/location-proof.js","/frame-packet.js","/xyz.js","/packing.js"):
            mime,text=srv.assets[name]
            require(b"'hardware'" in text,"unrecognised frame discriminator")
            content=text.replace(b"'hardware'",b"'generated'").replace(
                b"OmniStereo-Studio",b"Synthetic-Motion-Test").replace(b".physical",b".simulated")
            srv.assets[name]=mime,content.replace("真板在线".encode(),"合成测试".encode())
        t=Thread(target=srv.serve_forever,args=(.05,),daemon=True)
        t.start()
        try:
            payload=dict(port=srv.server_port,nonce=srv.test_key,duration=round(count*PERIOD*1000.))
            flags=getattr(subprocess,"CREATE_NO_WINDOW",0)
            with subprocess.Popen(["node",str(DRIVER/"motion_client.cjs")],cwd=DRIVER,
                        creationflags=flags,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,encoding="utf-8",errors="replace") as child:
                try:
                    child.stdin.write(json.dumps(payload))
                    child.stdin.close()
                    child.stdin=None
                    first=child.stdout.readline()
                    if first.strip()!="READY":
                        _,err=child.communicate(timeout=8)
                        raise RuntimeError("headless startup "+err[-550:])
                    state={}
                    yield state
                    srv.source_done.set()
                    body,err=child.communicate(timeout=20)
                    require(not child.returncode,"headless motion "+err[-460:])
                    state.update(json.loads(body))
                finally:
                    if child.poll() is None:
                        child.terminate()
                        child.wait(timeout=10)
        finally:
            srv.shutdown()
            t.join(5)


def reconcile(pipe,profile,state,events,steps):
    def anchor(data):
        t,u,mark=min(data,key=lambda x:x[1]-x[0])
        return (t+u)*.0005,mark,(u-t)*.5
    a,p,e0=anchor(state["before"])
    b,q,e1=anchor(state["after"])
    require(max(e0,e1)<20 and abs(q-p-b+a)<.05 and b>a,"test clocks")
    def clock(t):
        return p+(q-p)*(.001*t-a)/(b-a)
    require(not state["errors"] and not state["faults"] and not state["retained"],
            "client fault "+str({k:state[k] for k in ("faults","errors","retained","decoded","draws")}))
    keys={i:"%08x-%016x-%08x"%(i,signal[0],signal[1]) for (_,i),signal
          in zip(profile.rx,profile.identity,strict=True)}
    allowed={"place","away","return"}
    draws,models,latency,poses=[],[],[],[]
    only_pose={i for _,i in profile.pose}
    require(all(steps[i-1] in allowed|{"translate"} for i in only_pose),
            "pose on an occluded or invalid exposure")
    changes=[]
    for ts,i,key,shown,pose in state["frames"]:
        when=clock(ts)
        changes.append((when,i,shown))
        if i is None:
            require(not shown and not pose and key is None,"phantom model")
            continue
        require(i in pipe.decisions and keys[i]==key,"different exposure in renderer")
        needed=pipe.decisions[i][2] is not None
        require(needed==shown,"model transfer changed")
        require((i in only_pose)==pose and not (pose and shown),"pose transfer changed")
        if pose:
            poses.append((when,i))
        draws.append((when,i))
        latency.append(1000.*(when-events[i]))
        if shown:
            require(steps[i-1] in allowed,"rendered model during motion, vacancy or occlusion")
            models.append((when,i))
    require(draws and min(latency)>=-max(e0,e1)-.8,"negative display latency")
    begin,end=events[1],events[len(steps)]+PERIOD
    def metric(rows):
        v=distinct(rows,begin,end)
        # Keep the same fixed source interval for every stage. Check every
        # trailing callback for valid lineage but don't credit it as live FPS.
        require(all(j<q and a<=b for (a,j),(b,q) in zip(rows,rows[1:]))
                and not v["repeated"] and not v["reversed"],"duplicate/out-of-order")
        v["after_last_period"]=sum(t>=end for t,_ in rows)
        require(v["count"]+v["after_last_period"]==len(rows),"before first input")
        return v

    latencies={}
    removal={}
    windows=[]
    last=None
    for i,phase in enumerate(steps,1):
        if phase==last:
            continue
        last=phase
        if phase not in allowed:
            continue
        j=i
        while j<=len(steps) and steps[j-1]==phase:
            j+=1
        model_frames=[when for when,id_ in models if i<=id_<j]
        require(model_frames,"static pose never presented: "+phase)
        latencies[phase]=round(1000.*(model_frames[0]-events[i]),2)
        gone=next((t for t,n,flag in changes if t>=events[j] and not flag),None)
        require(gone is not None,"did not retract "+phase)
        removal[phase]=round(1000.*(gone-events[j]),2)
        # Fixed observation period after FIRST SECOND, even if no model yet.
        seg_start=events[i]+1.
        # Use identical source exposures in all three counts. An in-flight
        # earlier model may reach the browser after the start of the window.
        admitted={k for k in range(i,j) if seg_start<=events[k]<events[j]}
        estimates={n for t,n in profile.cube if seg_start<=t<events[j] and n in admitted}
        displayed={n for t,n in models if seg_start<=t<events[j] and n in admitted}
        require(displayed<=estimates<=admitted, "static window identity")
        windows.append(dict(name=phase,period_s=round(events[j]-seg_start,3),sensor=len(admitted),
                            estimates=len(estimates),displayed=len(displayed),
                            model_hz=round(len(displayed)/(events[j]-seg_start),3)))
    wrong=sum(d[2] is not None and steps[i-1] not in allowed for i,d in pipe.decisions.items())
    return dict(browser=metric(draws),rendered_models=metric(models),delay_ms=summary(latency),
                rendered_poses=metric(poses),pose_inputs=len(only_pose),
                translate_poses=sum(steps[i-1]=="translate" for t,i in poses),
                onset_ms=latencies,withdraw_ms=removal,wrong_models=wrong,
                anchor_ms=round(max(e0,e1),3),fixed_static_after_one_s=windows,
                render_errors=state["errors"])


def trial(mode="OSR2", workers=2):
    if not os.environ.get("NODE_PATH"):
        print("Node must be able to resolve playwright.",flush=True)
    scene=rays.Scene(z=1220.)
    engine=Fixture(scene,mode)
    profile=Profile()
    steps=[name for name,count in SCHEDULE for _ in range(count)]
    events={}
    samples=generated_records(engine,steps,workers)
    profile.begin=time.perf_counter()
    with SimPanel(engine.view,engine.geom,automatic=True,diagnostics=True,chart=True,
                  registration_grid=engine.grid,refinement="refine",profiler=profile) as pipe:
        with fixture_browser(pipe,len(steps)) as state:
            start=time.perf_counter()+.05
            for i,block in enumerate(samples,1):
                target=start+(i-1)*PERIOD
                if time.perf_counter()<target:
                    time.sleep(max(0.,target-time.perf_counter()))
                require(not pipe.fault,pipe.fault)
                events[i]=engine.send(block)
        profile.end=time.perf_counter()
    require(engine.view.dec.validated==len(steps)==len(profile.rx)
            and engine.rx.delivery.relay_loss==0,"receiver did not validate all generated exposures")
    record=reconcile(pipe,profile,state,events,steps)
    record.update(accelerated=pipe.auto.kernels is not None,
                  kernel_counts={name:pipe.auto.stats[name] for name in
                                 ("fast_inputs","fast_patches","portable_inputs","portable_patches")})
    record.update(type="generated_headless_motion",protocol=mode,board=False,blind=False,images=False,
                  measured_screen=False,accuracy_verified=False,
                  emulated_hz=round((len(events)-1)/(events[len(events)]-events[1]),3),
                  scheduler_delay_ms=summary([1000.*(t-start-(i-1)*PERIOD) for i,t in events.items()]),
                  inputs=len(events),analysed=len(profile.pc),published=len(profile.cube))
    record.update(schedule_valid=abs(record["emulated_hz"]-1/PERIOD)<.1 and
                  record["scheduler_delay_ms"][2]<=5.,
                  floor_400=record["browser"]["min_count"]>=400,
                  first_second=all(t<=1000 for t in record["onset_ms"].values()),
                  all_retractions=all(t<=250 for t in record["withdraw_ms"].values()))
    record.update(stationary_30=all(r["model_hz"]>=30 for r in record["fixed_static_after_one_s"]),
                  stationary_40=all(r["model_hz"]>=40 for r in record["fixed_static_after_one_s"]),
                  independent_moving_min8=record["translate_poses"]>=8)
    print("Generated test only",record)
    save("generated_motion",record)
    require(not record["wrong_models"] and max(record["withdraw_ms"].values())<=250.,
            "wrong or late model")


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=("OSR2","OSR3"),default="OSR2")
    p.add_argument("--workers",type=int,choices=(1,2),default=2)
    trial(**vars(p.parse_args()))
