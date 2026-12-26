"""Separate missing wire frames from a slow client in one validated local run.

Only interior NIC counter intervals are assigned a CPU/load band. A band
is not a contiguous benchmark and correlation is not causation. No device
enumeration, machine identifiers or process names are included.
"""
import argparse
from bisect import bisect_left
from collections import defaultdict
import re

from dev_roll import OUT, read, require, save
from dev_pixels import get, RESULTS, sha
from verify_chain import align
from wire_watch import load
from cadence_audit import explain


def totals(intervals):
    t=sum(row[0] for row in intervals)
    return dict(seconds=round(t,3),samples=len(intervals),
                rx_hz=round(sum(r[1] for r in intervals)/t,2),
                client_hz=round(sum(r[2] for r in intervals)/t,2),
                driver_discards=sum(r[3] for r in intervals),
                driver_discards_s=round(sum(r[3] for r in intervals)/t,2),
                driver_errors=sum(r[4] for r in intervals))


def classify(rows,rx,client):
    require(len(rows)>=2 and all(r[0]<=r[1] and len(r)==8 for r in rows)
            and all(i[1]<j[0] and min(b-a for a,b in zip(i[2:6],j[2:6]))>=0
                    for i,j in zip(rows,rows[1:])),"need valid host counters")
    groups=defaultdict(list)
    for prev,cur in zip(rows,rows[1:]):
        s,e=(prev[0]+prev[1])*.5,(cur[0]+cur[1])*.5
        def count(t):
            return bisect_left(t,e)-bisect_left(t,s)
        rc,nc=count(rx),count(client)
        row=(e-s,rc,nc,cur[4]-prev[4],cur[5]-prev[5])
        for key in ("total","discard" if row[3] else "clear",
                    "cpu_lt60" if cur[6]<60 else "cpu_60_85" if cur[6]<85 else "cpu_ge85",
                    "ram_lt512" if cur[7]<512*1048576 else "ram_ge512"):
            groups[key].append(row)
    return {key:totals(v) for key,v in groups.items()}


def report(name):
    require(re.fullmatch(r"chain_\d{8}_\d{6}_\d{6}\.json",name),"chain name")
    chain=read(name)
    station,browser,wire=map(chain.get,("station","browser","wire"))
    require(re.fullmatch(r"contest_\d{8}_\d{6}_\d{6}",station)
            and re.fullmatch(r"browser_\d{17}\.json",browser)
            and wire and re.fullmatch(r"wire_\d{8}_\d{6}_\d{6}\.json",wire),"not a full counter run")
    dest=RESULTS/station
    require(dest.resolve(strict=True)==dest and (OUT/browser).resolve(strict=True)==OUT/browser and
            sha(dest/"start.json")==chain["start"] and sha(dest/"summary.json")==chain["station_proof"] and
            sha(dest/"trace.json")==get(dest/"summary.json")["trace"] and sha(OUT/browser)==chain["source"]
            and sha(OUT/wire)==chain["wire_sha"],"different trial")
    samples=load(wire,station,browser)
    processors=read(wire).get("processors")
    trace=get(dest/"trace.json")
    rx=[r[0] for r in trace["rx"]]
    require(rx==sorted(rx),"receiver clock")
    out=[]
    for entry,measured in zip(get(OUT/browser)["views"],chain["measured"],strict=True):
        v=entry["trace"]
        a,s,_=align(v["before"],trace["begin"])
        b,e,_=align(v["after"],trace["begin"])
        def t(ms):
            return s+(e-s)*((v["start"]+ms)*.001-a)/(b-a)
        draw=[t(value) for value in v["times"]]
        start,end=t(0),t(v["duration"])
        interior=[r for r in samples if r[0]>=start and r[1]<end]
        result=classify(interior,rx,draw)
        require(measured["view"]==v["view"] and draw==sorted(draw)
                and len(draw)==measured["stages"]["browser"]["count"]
                and result["total"]["driver_discards"]==measured["nic"]["driver_discards"],
                "inconsistent counts")
        print(name,v["view"],"interior samples only, s / rx fps / JS fps / discards per second")
        for key,item in result.items():
            print(key,item["seconds"],item["rx_hz"],item["client_hz"],item["driver_discards_s"])
        if len(draw)>=2:
            cadence=explain(trace,v,draw,measured["anchor_uncertainty_ms"],measured.get("exposure_flow"))
            print("Longest interior interval",cadence["worst"])
            print("Intervals over 100 ms",cadence["stalls_over_100ms"])
        else:
            cadence=None
        analysis=dict(view=v["view"],counter_groups=result,cadence=cadence)
        if measured.get("exposure_flow") is not None:
            import reentry_capacity
            budget=reentry_capacity.evaluate(trace,v,measured["exposure_flow"])
            analysis["reentry_capacity"]=budget
            print("Disjoint post-gap runs",budget["after_gap"])
            print("Opportunity only (cost ms, drawings, runs with a drawing)",
                  [(r["cold_ms"],r["drawn"],r["runs_with_draw"]) for r in budget["estimates"]])
        if processors is not None:
            import core_intervals
            profile=core_intervals.classify(processors,interior,start,end)
            analysis["processors"]=profile
            print("Global CPU counters, not NIC-specific",profile["coverage"])
            for key in ("clear","discard","unknown"):
                if profile.get(key):
                    print(key,"aligned seconds",profile[key]["seconds"],"DPC + ISR leaders",
                          profile[key].get("leaders",[]))
        out.append(analysis)
    return dict(input_sha=sha(OUT/name),source=name,items=out)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("chains",nargs="+")
    groups=[report(name) for name in p.parse_args().chains]
    save("link_diagnosis",dict(groups=groups,source="interior counter snapshots",images=False,
                               separate_counter_groups=True,causal=False))
