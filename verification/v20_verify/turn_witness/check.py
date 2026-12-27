"""Independent LIVE-only experiments. No recordings, network, board or PDS."""
from pathlib import Path
import argparse
from collections import Counter
from dataclasses import replace
from hashlib import sha256
import json
import sys
from time import perf_counter

from laboratory import Rig, create, decoded, depth_stress, Track, wire, np, cv2


def insist(test,reason):
    if not test:
        raise AssertionError(reason)


def no_claim(status):
    insist(status.get("diagnostic_only") is True and status.get("current") is False
           and status.get("identity_verified") is False
           and status.get("accuracy_verified") is False
           and status.get("metric_authorized") is False
           and status.get("requires_external_witness") is True,"unexpected_authority")


def selected(steps):
    arr=np.array(steps)
    return dict(zip(("p50","p95","p99","max"),np.round(np.percentile(arr,[50,95,99,100]),3)))


def contract():
    rig=Rig(45)
    cam=rig.cam
    a=rig.frame(rig.angles[0])
    b=rig.frame(rig.angles[0])
    f0=decoded(0,a)
    f1=decoded(1,b)
    successes=[]

    def expect(track,status,kind):
        no_claim(status)
        if status.get("terminal") or "compatible" in status:
            no_claim(track.report([0,1,2]))
        insist(status["reason"]==kind,status)
        successes.append(kind)

    for item,why in [
        (replace(f1,seq=42),"gap_or_replay"),
        (replace(f1,seq=0),"gap_or_replay"),
        (replace(f1,tick=600),"cut_clock"),
        (replace(f1,first_s=1.,complete_s=1.02),"cut_clock"),
        (replace(f1,complete_s=.50),"expired_live"),
        (replace(f1,segment=1),"source_changed"),
        (replace(f1,profile=replace(f1.profile,cfg_epoch=44)),"source_changed"),
        (replace(f1,profile=replace(f1.profile,swap=True)),"source_changed"),
        (replace(f1,profile=replace(f1.profile,session_id=701)),"source_changed"),
        (replace(f1,profile=replace(f1.profile,peer=("127.0.0.2",52010))),"source_changed"),
        (replace(f1,pixels=True),"decoded_live_required"),
        (replace(f1,dt=f1.line_r+1),"invalid_exposure"),
        (replace(f1,preview=f1.preview.copy()),"unverified_live"),
        (decoded(1,a),"repeated_exposure")]:
        t=Track(cam)
        insist(t.observe(f0)["visible"],"initial_sample")
        expect(t,t.observe(item),why)
        insist(t.observe(f1)["terminal"],"terminal_must_persist")

    t=Track(cam)
    insist(t.observe(replace(f0,seq=wire.MASK32,tick=wire.MASK64-799))["visible"],"wrap_first")
    insist(t.observe(replace(f1,seq=0,tick=f1.tick-800))["visible"],"wrap_second")
    expect(t,t.feed(1,*a),"source_changed")
    t=Track(cam)
    insist(t.feed(0,*a)["visible"],"base")
    expect(t,t.feed(1,*a),"repeated_exposure")
    t=Track(cam)
    t.cut("user_cut")
    expect(t,t.feed(0,*a),"user_cut")
    t=Track(cam)
    expect(t,t.feed(0,a[0],a[1],a[2]|4),"not_live_flags")
    t=Track(cam)
    expect(t,t.feed(0,a[0] ^ 1,a[1],a[2]),"not_live_luma")
    t=Track(cam)
    expect(t,t.feed(0,*a,low4=True),"not_packed_luma")
    t=Track(cam)
    expect(t,t.feed(0,a[0],np.full_like(a[1],6144),a[2]),"illegal_disparity")
    t=Track(cam)
    expect(t,t.feed(0,a[0],a[1],np.zeros_like(a[2])),"missing_floor")
    t=Track(cam)
    expect(t,t.feed(0,a[0][:480],a[1],a[2]),"wrong_native_raster")
    t=Track(cam)
    expect(t,t.report([]),"three_stops_required")
    expect(t,t.report([(0,9),(11,21),(22,32)]),"need_eleven_per_stop")
    expect(t,t.report([(0,10),(11,21),(22,32)]),"stop_not_observed")
    t=Track(cam)
    expect(t,t.feed(0,*rig.frame(None)),"no_foreground")
    insist(t.feed(1,*a)["visible"],"enter_from_empty")
    return dict(contract_checks=len(successes),refusals=dict(Counter(successes)),
                seq_and_tick_wrap=True)


def trial(seed,scenario,dwell=12,stream="offline"):
    rig,seq,ranges=create(seed,dwell=dwell,scenario=scenario)
    if scenario=="camera":
        rig.white[::51]=204
        rig.white[:,::43]=34
    if scenario=="blank":
        for plane in rig.tiles[0]:
            plane[:]=170
    stress=scenario=="stress"
    rng=np.random.default_rng(10831+seed)
    trace=sha256(b"turn_witness.v1\0wire\0")
    fields=[]
    watch=Track(rig.cam)
    visible=0
    total=Counter()
    elapsed=[]
    tracked=[]
    longest=0
    for index,key in enumerate(seq):
        y,q,f=rig.frame(**key)
        if stress:
            depth_stress(rng,q,f)
        if scenario=="camera":
            shift=min(8,max(0,index-dwell-2))
            y,q,f=(np.roll(a,shift,1) for a in (y,q,f))
        if scenario=="depth_slip" and index==dwell+9:
            # No appearance change. Offset only above-floor returns by 8 px.
            active=(q<6144)&(q>rig.floor.astype("i4")+64)
            q[active]+=512
        if stream=="wire":
            frame=decoded(index,(y,q,f))
            fields.append(frame.crc)
            if index<=ranges[-1][1]:
                trace.update(index.to_bytes(4,"big")+frame.crc.to_bytes(4,"big"))
            start=perf_counter()
            result=watch.observe(frame)
        else:
            compact=stream=="nibbles"
            if compact:
                y=y>>4
            start=perf_counter()
            result=watch.feed(index,y,q,f,low4=compact)
        elapsed.append((perf_counter()-start)*1000.)
        no_claim(result)
        total[result["reason"]]+=1
        visible+=result["visible"]
        longest=max(longest,result["stable_count"])
        if result["visible"] and result["linked"]:
            tracked.append(result["stereo_links"])
    start=perf_counter()
    outcome=watch.report(ranges)
    report_ms=(perf_counter()-start)*1000.
    no_claim(outcome)
    ok=outcome["compatible"]
    expected=scenario in ("turn","stress")
    out=dict(seed=seed,scenario=scenario,stream=stream,
             expected=expected,compatible=ok,matched=ok==expected,
             reason=outcome["reason"],frames=len(seq),visible=visible,
             statuses=dict(total),longest_static=longest,ms=selected(elapsed),
             min_flow_depth=min(tracked,default=0),report_ms=round(report_ms,3))
    insist(outcome["additional_veto"] is not ok,"contradictory_status")
    if ok:
        insist(outcome["request"]==ranges and outcome["chain_still_observed"],"origin")
        if stream=="wire":
            insist(outcome["trace_sha256"]==trace.hexdigest(),"wire_digest")
            for (a,b),stop in zip(ranges,outcome["stops"],strict=True):
                insist(fields[a:b+1]==stop["payload_crc32"],"burst_crc_binding")
        links=outcome["bridges"]
        # Independent diagnostics only, not a gate or a trigger for a retry.
        turn=np.array([v["turn_deg"] for v in links])
        expected_yaw=np.degrees(np.diff(rig.angles))
        out.update(common=outcome["common_tracks"],printed=outcome["distinct_across_three"],
                   min_direct=min(v["min_direct_stereo"] for v in links),
                   min_unique=min(v["distinct_patches"] for v in links),
                   trace_sha256=outcome["trace_sha256"],
                   max_abs_yaw_error_deg=round(float(np.max(abs(turn-expected_yaw))),3))
        insist(watch.report([(0,10),(1,11),ranges[2]])["additional_veto"],"overlap")
        insist(watch.report([ranges[2],ranges[1],ranges[0]])["additional_veto"],"order")
        if stream=="wire":
            ends=[z for _,z in ranges]
            insist(watch.report(ends)==outcome,"end_id_path")
            out["end_id_path"]=True
            status=watch.observe(decoded(len(seq),rig.frame(None)))
            insist(not status["visible"],"missing_foreground")
            stale=watch.report(ranges)
            insist(not stale["chain_still_observed"] and not stale["current"],"stale")
            watch.cut("signal_lost")
            insist(watch.report(ranges)["additional_veto"],"cut_must_invalidate")
    if scenario=="stationary":
        insist(visible==len(seq) and longest==len(seq)-1,"lost_unmoving_box")
    return out


# Fixed inputs, all outcomes retained. No search or selection by model response.
SETS={
    "turn":[(811,"turn",12,"wire"),(173,"turn",12,"nibbles"),
            (241,"turn"),(569,"turn")],
    "stress":[(101,"stress"),(227,"stress")],
    "negative":[(103,"swap"),(107,"empty"),(109,"occlusion"),(113,"flex"),
                (127,"slide"),(131,"blank"),(137,"camera"),(139,"depth_slip"),
                (421,"camera")],
    "long":[(149,"stationary",120),(151,"turn",176)]
}


def fingerprints():
    here=Path(__file__).resolve().parent
    root=here.parents[2]
    package=root/"software"/"host_pc"/"geometry_v11"/"v20"
    files=[*here.glob("*.py"),*(package/"turn_witness").glob("*.py"),
           package/"wire.py",package/"hd_probe.py",root/"software"/"host_pc"/"udp_contest_v9.py"]
    return {p.relative_to(root).as_posix():sha256(p.read_bytes()).hexdigest()
            for p in sorted(files)}


def main():
    arg=argparse.ArgumentParser()
    arg.add_argument("--group",choices=["contract",*SETS,"all"],default="contract")
    arg.add_argument("--record",action="store_true")
    cfg=arg.parse_args()
    if cfg.record and cfg.group!="all":
        arg.error("record requires all groups")
    results=[]
    receipt=dict(python=sys.version.split()[0],cv2=cv2.__version__,numpy=np.__version__,
                 opencv_threads=cv2.getNumThreads(),group=cfg.group,
                 diagnostic_only=True,synthetic_analytic_q6=True,results=results)
    if cfg.group in ("contract","all"):
        receipt.update(contract())
        print("negative contracts",receipt["contract_checks"],"wrap OK",flush=True)
    for group,items in SETS.items():
        if cfg.group in (group,"all"):
            for args in items:
                r=trial(*args)
                results.append(r)
                print(r["seed"],r["stream"],r["scenario"],r["frames"],r["reason"],
                      r.get("common","-"),r.get("printed","-"),r.get("max_abs_yaw_error_deg","-"),
                      r["ms"]["p50"],r["ms"]["p95"],r["report_ms"],flush=True)
    receipt["matched"]=sum(r["matched"] for r in results)
    receipt["total_frames"]=sum(r["frames"] for r in results)
    try:
        import psutil
        receipt["peak_ws_mib"]=round(psutil.Process().memory_info().peak_wset/1048576.,2)
    except (ImportError,AttributeError):
        receipt["peak_ws_mib"]=None
    receipt["sha256"]=fingerprints()
    if cfg.record:
        path=Path(__file__).with_name("receipt.json")
        path.write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    print("expected",receipt["matched"],"/",len(results),
          "frames",receipt["total_frames"],"peak MiB",receipt["peak_ws_mib"])
    if receipt["matched"]!=len(results):
        raise SystemExit(1)


if __name__=="__main__":
    main()
