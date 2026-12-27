"""Chronological OSH4 source -> Windows IOCP -> Station -> CPU texture.

No monitor, board, or disk-cached result enters the timing interval.
"""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime
import json
from multiprocessing import freeze_support
import os
from time import perf_counter as clock, thread_time, process_time

for var in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[var]="1"   # test process and its child only
from source import (BASE, HERE, OUT, PERIOD, ROOT, TEST, Source, build, digest, memory,
                    np, require, sockets, tick, upstream, w, TIME_NAMES)
import cv2
from geometry_v11 import queued_reader as qr
from geometry_v11.v20 import link, wire_native as fast
from geometry_v11.v20.cadence import IsolatedStation
from geometry_v11.v20.cadence import live as vector
from geometry_v11.v20.cadence import ingress, project_views, stream


def code():
    files=[HERE/"sender.cpp", BASE/"wire_native.cpp", BASE.parent/"queued_reader.py",
           BASE/"cadence/live.cpp",BASE/"cadence/ingress.cpp",qr.SOURCE]
    for folder in (HERE,BASE/"cadence",BASE/"resection",BASE):
        files.extend(folder.glob("*.py"))
    files.extend(HERE.parent/f for f in ("turn_link.py","loopback.py","fixture.py"))
    return {str(f.relative_to(ROOT).as_posix()):digest(f) for f in files}


def emit(where, data):
    with where.open("x", encoding="utf8") as fp:
        json.dump(data, fp, ensure_ascii=False, allow_nan=False,
                  default=lambda a:a.tolist(), separators=(",",":"))
    return digest(where)


def windows(t, start=None, stop=None):
    out={}
    for w in (1,5,10):
        ends=t[t>=t[0]+w]
        if start is not None and stop-start>=w:
            ends=np.r_[start+w, t[t>=start+w],stop]
        out[str(w)]=int(np.min(np.searchsorted(t,ends)-np.searchsorted(t,ends-w))) if len(ends) else None
    return out


def stats(times):
    return np.round(np.percentile(np.asarray(times)*1.e3,[50,95,99,100]),4).tolist()


def project_receipt(selected,cam):
    """Post-run numeric geometry for synthetic renderers. No profile is registered."""
    if selected is None:
        return None
    witness,(ticket,matrix,decision)=selected
    poses=project_views(matrix,decision,cam)
    out=[]
    for pose,(first,last,tick) in zip(poses,ticket.source,strict=True):
        out.append(dict(first=first,last=last,end_tick=tick,**vars(pose)))
    return dict(views=out,series=ticket.run,confirmed_on=ticket.last_live[0],
                first_corroborated=witness,computed_after_trial=True,
                physical=False,accuracy_verified=False,repeat_only=True)


def run(s, args):
    cv2.setNumThreads(1)
    qr.build("iocp")
    fast.build()
    if args.batched:
        ingress.build()
    lib=ingress.library() if args.batched else qr.library("iocp")
    rx,tx=sockets()
    live,still=[],[]
    reader=[]
    decisions={}
    reviewed=None
    monitor=upstream.Monitor(s.periods)
    monitor.starts=s.starts
    with rx,tx,ThreadPoolExecutor(max_workers=1) as pool:
        binding=replace(TEST, peer=tx.getsockname())
        typ=IsolatedStation if args.mode=="isolated" else link.Station
        if args.vector:
            vector.build()
        dec=(ingress.BatchedDuplex if args.batched else
             vector.VectorDuplex if args.vector else link.Duplex)(binding)
        buf=fast.Buffer()
        raster=(vector.VectorRaster if args.vector else fast.Raster)()
        settings=dict(defer_joint=True) if args.defer else {}
        station=typ(binding,s.camera,calibrated_id=binding.calib_id,solver=args.solver,**settings)
        session=qr.Session(lib,"iocp",rx,binding.peer)
        try:
            started=clock()
            phase=started
            cpu=thread_time()
            process=process_time()
            ft=pool.submit(s.launch,tx,not args.spin)
            done=None
            while clock()-started<s.periods*PERIOD*2.+10.:
                n=session.read(buf)
                now=clock()
                if n<0:
                    raise OSError("IOCP",-n)
                for f in dec.batch(buf,n):
                    decoded=clock()
                    mark=station.accept(f)
                    # A corroborated primary alone does not license the last
                    # *selected* hypothesis if those were different boxes.
                    selected=bool(mark and args.defer and
                                  stream._supports_selection(station,f,mark))
                    accepted=clock()
                    require((f.tick,f.line_l,f.line_r,f.dt)==(tick(f.seq),865,865,-104),"stamps")
                    if not mark:
                        still.append(dict(seq=f.seq,start=f.first_s,crc=f.crc,complete=f.complete_s,
                                          decoded=decoded,accepted=accepted))
                        continue
                    require(f.crc==s.crcs[f.seq-1],"wrong image")
                    tex=raster.draw(f)
                    require(tex.shape==(720,1280,4),"raster")
                    delivered=clock()
                    monitor(station,f,mark,delivered)
                    if selected and reviewed is None:
                        reviewed=f.seq,station.last_joint
                    obs=station.result
                    if obs is not None and obs.last not in decisions:
                        audit=obs.audit
                        decisions[obs.last]=dict(requested=args.solver,first=obs.first,
                            last=obs.last,via=f.seq,reported=audit.get("solver"),
                            surface_reason=audit.get("surface_reason"),panel_ms=audit.get("panel_ms"),
                            options={name:note["accepted"]
                                     for name,note in audit.get("panel",{}).items()})
                    live.append(dict(seq=f.seq,crc=f.crc,tick=f.tick,start=f.first_s,complete=f.complete_s,
                                     decoded=decoded,accepted=accepted,delivered=delivered,
                                     valid=mark["compatible"],end=mark["measurement_end"],
                                     selected=selected))
                if not n:
                    dec.expire(now)
                    station.expire(now)
                after=clock()
                if now-phase>.003 or after-now>.003:
                    reader.append((now,n,now-phase,after-now))
                phase=after
                if done is None and ft.done():
                    info=ft.result()
                    done=clock()
                if done and ((live and live[-1]["seq"]==s.periods) or after-done>.5):
                    break
            info=ft.result()
            info.update(reader_cpu=thread_time()-cpu,total_process_cpu=process_time()-process)
        finally:
            try:
                peak=session.close()
            finally:
                station.close()
    return dict(source=info,solver=args.solver,decisions=list(decisions.values()),
                historical=project_receipt(reviewed,s.camera),
                mixed=getattr(dec,"mixed",0),ordered=getattr(dec,"ordered",0),
                peak=peak,native=session.stats,live=dict(dec.live.counts),
                still=dict(dec.still.counts),join=dict(station.collect.counts),station=dict(station.counts),
                fit=list(getattr(station,"fit_history",())),monitor=monitor.report(),
                merge=list(getattr(station,"merge_history",()))), dict(
                    textures=live, still=still, slow_polls=reader,
                    spans=[{k:getattr(a,k) for k in TIME_NAMES} for a in s.spans])


def summarize(s, result, trace):
    live, still=trace["textures"], trace["still"]
    spans=trace["spans"]
    def vector(key, rows=live):
        return np.asarray([rec[key] for rec in rows])
    require(len(live)>1,"no textures")
    d=vector("delivered")
    sh=result["source"]
    a=vector("first",spans)
    stop=max(sh["stop"],d[-1]+1.e-8)
    t0=sh["start"]
    actual=(len(live))/(stop-t0)
    low=windows(d,t0,stop)
    internal=windows(d)
    m=result["monitor"]
    ack=m["confirmed"]
    frame_times={r["seq"]:r["delivered"] for r in live}
    replay_end={r["seq"]:r["accepted"] for r in still}
    fits=[]
    for idx in s.starts:
        if idx+7 in ack and idx+7 in replay_end:
            t1=replay_end[idx+7]
            t2=frame_times[ack[idx+7]]
            t=a[idx-1+8]
            fits.append(dict(first=idx,last=idx+7,via=ack[idx+7],
                             replay_ms=(t1-t)*1e3,after_replay_ms=(t2-t1)*1e3,
                             source_to_ack_ms=(t2-a[idx-1])*1e3))
    expected=[j+k for j in s.starts for k in range(8)]
    checks=dict(
        packets=sh["count"]==result["native"]["packets"],
        live=vector("seq").tolist()==list(range(1,s.periods+1)),
        still=vector("seq",still).tolist()==expected,
        duration=stop-t0+1.e-6>=s.periods*PERIOD and np.min(np.diff(a))>=PERIOD-1.e-6,
        alive=actual>=40.,
        limits=all((low[str(k)] or 0)>=40*k and (internal[str(k)] or 0)>=40*k for k in (1,5,10)),
        confirms=len(fits)==len(s.starts) and (len(s.starts)==1 or m["completed"]),
        stale=(not m["stale_confirmations"] and not any(r["valid"] for r in live[-10:])))
    result.update(checks=checks,gate=bool(len(s.starts)==3 and all(checks.values())),
                  delivered=len(live), fps=actual, target=1./PERIOD, elapsed_s=stop-t0,
                  window_count_min=internal, full_window_min=low, frame_gap_ms=stats(np.diff(d)),
                  source_window_min=windows(a,t0,sh["stop"]), source_frame_gap_ms=stats(np.diff(a)),
                  source_drift_ms=stats(a-vector("expected",spans)),
                  source_stage_peak_ms={key:stats(vector(key,spans)) for key in TIME_NAMES[4:]},
                  to_texture_ms=stats(d-a[vector("seq")-1]),
                  endpoint_to_texture_ms=stats(d-vector("complete")),
                  decode_ms=stats(vector("decoded")-vector("complete")),
                  accept_ms=stats(vector("accepted")-vector("decoded")),
                  raster_ms=stats(d-vector("accepted")), turn_latency=fits,
                  source_templates=len(set(s.crcs)), inputs=s.inputs)


def main():
    p=ArgumentParser()
    p.add_argument("--mode",choices=("isolated","thread"),default="isolated")
    p.add_argument("--solver",choices=("joint","surface","panel"),default="surface")
    p.add_argument("--pilot",action="store_true",help="preflight with one group, no full gate")
    p.add_argument("--spin",action="store_true",help="skip per-handle timer in test sender")
    p.add_argument("--vector",action="store_true",help="bit-exact SSSE3 LIVE and BGRX")
    p.add_argument("--batched",action="store_true",help="128 packets/terminal wake and stable split")
    p.add_argument("--defer",action="store_true",help="merge confirmed third view in fit process")
    args=p.parse_args()
    require(not args.defer or args.mode=="isolated","defer requires the fit process")
    require(not args.batched or args.vector,"batched requires vector")
    free=memory()
    before=code()
    binary=build()
    folder=OUT/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder.mkdir(exist_ok=False)
    print(folder,free,args,flush=True)
    s=Source(binary,"center_near","moving_a","center_near",425 if args.pilot else 2500,0,
             1 if args.pilot else 3)
    result,trace=run(s,args)
    result.update(trace_hash=emit(folder/"trace.json",trace),code=before,unchanged=code()==before,
                  binary=digest(binary),scope="synthetic_windows_localhost_CPU_BGRX",args=vars(args),
                  native_decode=digest(fast.names()[0]),
                  queue_binary=(digest(ingress._paths()[1]) if args.batched else qr.version("iocp")["dll"]),
                  live_decode=digest(vector._paths()[0]) if args.vector else None)
    summarize(s,result,trace)
    if args.defer and not args.pilot:
        result["checks"]["merge"]=len(result["merge"])==1
        result["gate"] &= result["checks"]["merge"]
        frames=trace["textures"]
        corroborated=[f["seq"] for f in frames if f["selected"]]
        result["selected_proofs"]=len(corroborated)
        result["checks"]["selected"]=bool(corroborated and result["historical"] and
            result["checks"]["merge"] and
            result["merge"][0]["confirmed_on"]<corroborated[0] and
            corroborated==list(range(corroborated[0],s.periods-9)) and
            all(f["valid"] and f["end"]==s.starts[-1]+7 for f in frames if f["selected"]))
        result["gate"] &= result["checks"]["selected"]
    if args.solver=="panel":
        result["checks"]["panel_executed"]=(len(result["decisions"])==len(s.starts)
                and all(o["panel_ms"] is not None and o["options"] for o in result["decisions"]))
        result["gate"] &= result["checks"]["panel_executed"]
    result["gate"] &= result["unchanged"]
    print("SHA256",emit(folder/"summary.json",result),flush=True)
    print({k:result[k] for k in ("gate","checks","fps","full_window_min","frame_gap_ms",
                                "source_drift_ms","endpoint_to_texture_ms","turn_latency",
                                "peak","live","still","station","unchanged")},flush=True)
    if args.pilot:
        require(all(result["checks"].values()),"pilot performance")
    else:
        require(result["gate"],"minute performance")


if __name__=="__main__":
    freeze_support()
    main()
