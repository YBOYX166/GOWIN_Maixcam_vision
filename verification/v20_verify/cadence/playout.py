"""Counterfactual bounds from sealed traces, never a new measured FPS.

CPU textures are released in source order. A proposed device-clock target
is causal and needs only the current texture, timestamp, and prior phase.
The STILL-overlap calculation is explicitly optimistic and diagnostic.
"""
from argparse import ArgumentParser
from bisect import bisect_right
from math import ceil
from statistics import median

from audit import PERIOD, check, read, scan

HZ=27_000_000
LIMIT=.120
MASK=(1<<64)-1


def schedule(rows,multiplier):
    phase=previous_tick=None
    release=[]
    for row in rows:
        tick=row["tick"]
        dt=PERIOD if previous_tick is None else ((tick-previous_tick)&MASK)/HZ
        check(abs(dt-PERIOD)<1.e-6,"device_tick")
        phase=row["start"] if phase is None else max(row["start"],phase+dt)
        release.append(max(row["delivered"],phase+multiplier*dt))
        previous_tick=tick
    return release


def overlap_bound(rows,still):
    # A bound only. It pretends every microsecond after a complete LIVE while
    # still work was in progress is recoverable, including scheduling delays.
    at=[]
    for row in rows:
        pause=sum(max(0.,min(row["decoded"],rec["accepted"])-
                      max(row["complete"],rec["complete"])) for rec in still)
        at.append(row["delivered"]-pause)
    return at


def ideal_refresh(times,start,stop):
    # Integer grid avoids off-by-one at exact multiples of 1/60 second.
    # Model a 60 Hz sink with no upload cost; count collisions explicitly.
    phases=64
    unit=60*phases
    last=ceil((stop-start)*unit)
    slots=[(t-start)*60. for t in times]
    lows=[]
    lost=[]
    for p in range(phases):
        seen=sorted({ceil(x-p/phases)*phases+p for x in slots})
        lost.append(len(times)-len(seen))
        lows.append(scan(seen,0,max(last,seen[-1]+1),unit)[0])
    return min(lows),max(lows),max(lost)


def report(run):
    s,sha=read(run,"summary")
    tr,digest=read(run,"trace")
    check(digest==s["trace_hash"] and s["unchanged"] is True,"damaged")
    rows=tr["textures"]
    original=[r["delivered"] for r in rows]
    start=s["source"]["start"]
    end=max(s["source"]["stop"],original[-1]+1.e-8)
    check([r["seq"] for r in rows]==list(range(1,2501)) and len(tr["still"])==24,
          "incomplete")
    print(run,sha,"OBSERVED",s["gate"],s["full_window_min"])
    k=max(range(40,len(rows)),key=lambda i:original[i]-original[i-40])
    f=rows[k]
    print("Worst 40 span ends at",f["seq"],"LIVE complete (ms)",
          round((f["complete"]-start)*1000.,4),"STILL overlaps:",
          [(x["seq"],round((x["complete"]-start)*1000.,4),
            round((x["decoded"]-x["complete"])*1000.,4),
            round((x["accepted"]-x["decoded"])*1000.,4))
           for x in tr["still"] if x["complete"]<f["decoded"] and f["complete"]<x["accepted"]])
    tests={"observed":original,"STILL bound":overlap_bound(rows,tr["still"])}
    for factor in (1.0,1.25,1.375,1.5):
        tests[f"model {factor}T"]=schedule(rows,factor)
    for name,times in tests.items():
        check(min(y-x for x,y in zip(times,times[1:]))>0.,"release_order")
        stop=max(end,times[-1]+1.e-8)
        low=[scan(times,start,stop,k)[0] for k in (1,5,10)]
        if name=="observed":
            check(low==[s["full_window_min"][str(k)] for k in (1,5,10)],"baseline")
        delay=[x-y for x,y in zip(times,original)]
        age=max(x-r["complete"] for x,r in zip(times,rows))
        queue=max(bisect_right(original,t)-i for i,t in enumerate(times))
        eligible=(min(delay)>=0. and max(delay)<=PERIOD and age<=LIMIT and queue<=2)
        gap=min(y-x for x,y in zip(times,times[1:]))
        worst=max(y-x for x,y in zip(times,times[40:]))
        print(name,low,"median/max hold, oldest, min gap, worst 40 (ms)",
              *[round(v*1e3,4) for v in (median(delay),max(delay),age,gap,worst)],
              "causal/bounded",eligible,"payload slots",queue,
              "ideal 60 Hz min/sec range and max collisions",ideal_refresh(times,start,stop))
    return (s["inputs"],s["binary"],[f["crc"] for f in rows+tr["still"]],
            [m["dims"] for m in s["monitor"]["observations"]],s["monitor"]["events"][-1]["joint"])


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("run",nargs="+")
    receipts=[report(name) for name in p.parse_args().run]
    if len(receipts)>1:
        print("Same inputs, sender, payloads, individual sizes, joint decision:",
              [all(items[0]==x for x in items) for items in zip(*receipts,strict=True)])
