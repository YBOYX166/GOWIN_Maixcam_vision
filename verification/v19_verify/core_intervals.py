"""Relate whole-machine busy, DPC and ISR windows to direct NIC counters.

Keep a PDH interval only if every overlapping NIC interval agrees on the
discard state. A transition, query gap or unobserved endpoint is unknown.
This is an observation, never a claim about which device caused an interrupt.
"""
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
import math

import core_load


def require(value, message):
    if not value:
        raise ValueError(message)


def summary(rows):
    groups = defaultdict(list)
    duration = 0.
    for row in rows:
        duration += row["end"] - row["begin"]
        for name, (busy,dpc,isr) in core_load.percentages(row).items():
            groups[name].append((row["ticks"],busy,dpc,isr))
    measured = {}
    for name, values in groups.items():
        ticks = sum(x[0] for x in values)
        avg = [sum(x[0]*x[i] for x in values)/ticks for i in range(1,4)]
        measured[name]=dict(busy=round(avg[0],3), dpc=round(avg[1],3), isr=round(avg[2],3),
                            combined=round(avg[1]+avg[2],3),
                            busy_ge_90_pct=round(100.*sum(x[0] for x in values if x[1]>=90)/ticks,2),
                            combined_peak=round(max(x[2]+x[3] for x in values),2))
    rank=sorted(measured, key=lambda k:(-measured[k]["combined"],k))
    return dict(intervals=len(rows), seconds=round(duration,5), logical=measured,
                leaders=[[name, measured[name]["combined"]] for name in rank[:3]])


def classify(processors, nic, start, end):
    full=core_load.inside(processors,start,end)
    coverage={k:full[k] for k in ("status","coverage_pct","invalid","valid","invalid_reasons","sample_hz")}
    require(len(nic)>=2 and all(len(v)==len(nic[0]) and len(v) in (6,8)
            and all(type(t) in (int,float) and math.isfinite(t) for t in v[:2])
            and start<=v[0]<=v[1]<end
            and all(type(x) is int and x>=0 for x in v[2:6])
            and (len(v)==6 or (type(v[6]) in (int,float) and 0<=v[6]<=100
                              and type(v[7]) is int and v[7]>=0)) for v in nic)
            and all(a[1]<b[0] and all(x<=y for x,y in zip(a[2:6],b[2:6]))
                    for a,b in zip(nic,nic[1:])), "NIC order or reset")
    target=set(full["cores"])
    times=[(r[0]+r[1])*.5 for r in nic]
    flags=[b[4]>a[4] for a,b in zip(nic,nic[1:])]
    groups=defaultdict(list)
    unknown=Counter()
    unjoined=0.
    for row in processors["rows"]:
        a,b=row["begin"],row["end"]
        if a<start or b>=end:
            continue
        lo,hi=bisect_right(times,a)-1,bisect_left(times,b)
        why=None
        if not row["valid"]:
            why="invalid_pdh"
        elif set(row["raw"])!=target:
            why="processor_set"
        elif lo<0 or hi>=len(times):
            why="outside_nic_span"
        elif any(times[i+1]-times[i]>.5 or max(nic[k][1]-nic[k][0] for k in (i,i+1))>.1
                 for i in range(lo,hi)):
            why="long_nic_query"
        else:
            state=set(flags[lo:hi])
            if len(state)!=1:
                why="transition"
            else:
                groups["discard" if True in state else "clear"].append(row)
        if why:
            unknown[why]+=1
            unjoined+=b-a
    accepted=sum(map(len,groups.values()))
    require(accepted+sum(unknown.values())==full["intervals"],"sample accounting")
    matched=sum(r["end"]-r["begin"] for g in groups.values() for r in g)
    require(math.isfinite(matched) and matched>=0 and matched<=end-start+1e-6,"invalid coverage")
    coverage.update(aligned=accepted, aligned_pct=round(100.*matched/(end-start),3))
    result=dict(coverage=coverage, logical_instances=len(target), diagnostic=True, specific_to_nic=False,
                unknown=dict(seconds=round(unjoined,5),intervals=sum(unknown.values()),reasons=dict(unknown)))
    for label, rows in groups.items():
        result[label]=summary(rows)
    return result
