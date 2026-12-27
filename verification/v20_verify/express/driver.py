"""Loopback OHX1 -> original LookaheadStation -> optional Latest.simulation()."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from time import perf_counter as clock, sleep
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent/"cadence"),str(HERE.parent)]
import bench as b
from express.source import ExpressSource, build, BATCH, recipe
from geometry_v11.v20.express import ExpressDuplex
from geometry_v11.v20.lookahead import LookaheadStation


def sources():
    files=b.code()
    for folder in (HERE,b.BASE/"compact",b.BASE/"express",b.BASE/"lookahead",
                   HERE.parent/"compact",HERE.parent/"combo",b.BASE/"viewer",HERE.parent/"viewer"):
        for f in folder.iterdir():
            if f.suffix in (".py",".js",".cjs",".html",".cpp") and f.is_file():
                files[f.relative_to(b.ROOT).as_posix()]=b.digest(f)
    return files


def process(s,screen=None,solver="panel",passive=True,compiled=True):
    """Signature matches viewer.terminal.process; compiled explicitly means OHX1."""
    if not isinstance(s,ExpressSource) or solver!="panel" or not compiled:
        raise ValueError("express_source_and_lookahead_required")
    pre=clock()
    lib=b.ingress.library()
    raster=b.vector.VectorRaster() if screen is None else None
    tx_start=clock()
    rx,tx=b.sockets()
    history=[]
    textures=[]
    selected=None
    monitor=b.upstream.Monitor(s.periods)
    monitor.starts=s.starts
    visits={}
    lag=None
    with rx,tx,ThreadPoolExecutor(1) as pool:
        binding=replace(s.profile,peer=tx.getsockname())
        decoder=ExpressDuplex(binding,s.grid,s.grid_sha,len(s.starts))
        buf=b.fast.Buffer()
        created=clock()
        station=LookaheadStation(binding,s.camera,calibrated_id=binding.calib_id)
        station_at=clock()
        collector=None
        last=None
        try:
            collector=b.qr.Session(lib,"iocp",rx,binding.peer)
            start=clock()
            flight=pool.submit(s.launch,tx,passive)
            end=None
            while clock()-start < s.periods*b.PERIOD*2+12:
                n=collector.read(buf)
                now=clock()
                if n<0:
                    raise OSError(-n,"IOCP")
                output=decoder.batch(buf,n)
                if not n:
                    decoder.expire(now)
                    station.expire(now)
                if decoder.failure and lag is None:
                    lag=decoder.failure
                    station.collect.cut(lag)
                    station.cancel_turns(lag)
                for f in output:
                    decoded=clock()
                    b.require((f.tick,f.line_l,f.line_r,f.dt)==(b.tick(f.seq),865,865,-104),
                              "capture_clock")
                    if f.full:
                        b.require(not decoder.failure and f.crc==s.history_crc[f.seq],
                                  "not_original_still")
                        b.require(station.accept(f) is None,"still_as_live")
                        history.append(dict(seq=f.seq,accepted=clock(),first=f.first_s,
                                            unlocked=f.complete_s,crc=f.crc))
                        continue
                    b.require(f.crc==s.crcs[f.seq-1],"unrelated_live")
                    mark=station.accept(f)
                    chosen=bool(b.stream._supports_selection(station,f,mark))
                    good=bool(mark["compatible"])
                    b.require(not lag or not (good or chosen),"invalid_output")
                    accepted=clock()
                    if screen is None:
                        raster.draw(f)
                    else:
                        screen.simulation(f,good,chosen)
                    sent=clock()
                    monitor(station,f,mark,sent)
                    if chosen and selected is None:
                        selected=f.seq,station.last_joint
                    obs=station.result
                    if obs is not None and obs.last not in visits:
                        visits[obs.last]=dict(last=obs.last,via=f.seq,solver=obs.audit.get("solver"),
                            panel_ms=obs.audit.get("panel_ms"),options=len(obs.audit.get("panel",{})))
                    textures.append(dict(seq=f.seq,complete=f.complete_s,tick=f.tick,
                        decoded=decoded,accepted=accepted,delivered=sent,valid=good,
                        end=mark["measurement_end"],selected=chosen))
                    last=f
                if end is None and flight.done():
                    info=flight.result()
                    end=clock()
                if end and ((last and last.seq==s.periods) or clock()-end>.5):
                    break
            info=flight.result()
        finally:
            try:
                if collector is not None:
                    peak=collector.close()
            finally:
                decoder.close()
                station.close()
    b.require(last is not None,"missing_live")
    summary=dict(source=info,native=collector.stats,peak=peak,staged=dict(decoder.staged),
        station=dict(station.counts),solver=solver,monitor=monitor.report(),decisions=list(visits.values()),
        merge=list(station.merge_history),history=b.project_receipt(selected,s.camera),
        join=dict(station.collect.counts),live=dict(decoder.live.counts),still=dict(decoder.still.counts),
        fit=list(station.fit_history),express=decoder.records,transport_error=decoder.failure,
        cold_ms=dict(ingress=(tx_start-pre)*1000,arm=(created-tx_start)*1000,
                     station=(station_at-created)*1000,total=(start-pre)*1000))
    trace=dict(textures=textures,still=history,
               spans=[{k:getattr(v,k) for k in b.TIME_NAMES} for v in s.spans],
               ohx1_unlock=decoder.ends)
    if screen is not None:
        deadline=clock()+1.
        while (not screen.records or screen.records[-1]["seq"]!=last.seq) and clock()<deadline:
            sleep(.005)
    return summary,trace,last


def audit(s,result,trace):
    """Additional requirements for both the CPU and browser versions."""
    expected=[start+i for start in s.starts for i in range(8)]
    actual=[v["seq"] for v in trace["still"]]
    confirmed=result["monitor"]["confirmed"]
    info=result["source"]
    starts=trace["spans"]
    numeric=[]
    for item in result["express"]:
        if "released_s" not in item:
            continue
        trigger=starts[item["first"]-1]["first"]
        replay=starts[item["first"]+7]["first"]
        entry=dict(first=item["first"],last=item["last"],
                   history_wire_ms=(item["wire_end_s"]-replay)*1000,
                   until_seal_ms=(item["seal_s"]-replay)*1000,
                   history_verify_ms=(item["decoded_s"]-item["seal_s"])*1000,
                   delivery_ms=(item["released_s"]-item["decoded_s"])*1000)
        ack=confirmed.get(item["last"])
        if ack is not None:
            receipt=next(row for row in trace["textures"] if row["seq"]==ack)["delivered"]
            entry["trigger_to_ack_ms"]=(receipt-trigger)*1000
            entry["after_unlock_ms"]=(receipt-item["released_s"])*1000
        numeric.append(entry)
    rules=dict(transport_ok=result["transport_error"] is None,
        no_full_still_on_wire=info["count"]==s.periods*1800+len(s.starts)*(BATCH+2),
        all_restored=actual==expected and all(row["crc"]==s.history_crc[row["seq"]]
                                             for row in trace["still"]),
        valid_groups=len(numeric)==len(s.starts) and all(
            t["join"].get("complete")==1 and t["join"]["matched"]==8 for t in result["express"]),
        station_join=result["join"].get("complete")==len(s.starts),
        live_source=result["native"]["packets"]==info["count"] and
                    [v["seq"] for v in trace["textures"]]==list(range(1,s.periods+1)),
        all_confirmed=len(confirmed)==len(s.starts),
        empty_end=not any(row["selected"] or row["valid"] for row in trace["textures"][-10:]))
    result.update(ohx1_checks=rules,latency=numeric)
    result["gate"] &= all(rules.values())
    return rules
