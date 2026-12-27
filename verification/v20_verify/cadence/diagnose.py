"""Decompose source drift and report low windows. Does not resample the trace."""
from argparse import ArgumentParser
import statistics

from audit import STARTS, PERIOD, check, read, scan


def budget(source,output,k=40):
    """Attribute internal k-frame gaps to time debt and latency variation.

    A gap (t[i], t[i+k]) longer than k/40 seconds contains at most k-1
    textures in some full window. This diagnostic complements scan(), which
    also measures the first and last partial exposure boundaries.
    """
    limit=k/40.
    spans=[]
    for i in range(len(source)-k):
        j=i+k
        injected=source[j]-source[i]
        delivered=output[j]-output[i]
        spans.append((delivered,i+1,j+1,injected,delivered-injected))
    worst,first,last,raw,delta=max(spans)
    print("Internal",k,"frame spans over budget: source / output / output only",
          sum(r>limit for _,_,_,r,_ in spans),
          sum(t>limit for t,*_ in spans),
          sum(t>limit and r<=limit for t,_,_,r,_ in spans))
    print(f"Worst {first}->{last} (ms): nominal + source debt + change in terminal latency = elapsed",
          *[round(1000.*n,4) for n in (k*PERIOD,raw-k*PERIOD,delta,worst)])


def investigate(run):
    s,receipt=read(run,"summary")
    t,record=read(run,"trace")
    check(s["trace_hash"]==record and len(t["spans"])==len(t["textures"])==2500,
          "incomplete_or_modified")
    a=t["spans"]
    images=t["textures"]
    check(all(f["seq"]==i for i,f in enumerate(images,1)),"missing_exposures")
    source=[x["first"] for x in a]
    output=[f["delivered"] for f in images]
    start=s["source"]["start"]
    stop=max(s["source"]["stop"],output[-1]+1.e-8)
    check(min(v-u for u,v in zip(source,source[1:]))>=PERIOD-1.e-6,"overclocked_source")
    print(run,receipt,"Original gate:",s["gate"])
    for name,series,end in (("start",source,s["source"]["stop"]),("output",output,stop)):
        print(name,{w:scan(series,start,end,w) for w in (1,5,10)})
    for k in (40,200,400):
        budget(source,output,k=k)
    # Classify the prior carrier because its send completion gates the next one.
    rows={}
    for seq,(prev,cur) in enumerate(zip(a,a[1:]),1):
        due=prev["first"]+PERIOD
        lag=cur["first"]-due
        overrun=max(0.,prev["last"]-due)
        gap=cur["first"]-max(due,prev["last"])
        check(gap>=-1.e-6 and abs(lag-overrun-gap)<1.e-6,"impossible_timeline")
        replay=any(k+8<=seq<k+8+210 for k in STARTS)
        fit=any(x["submit_s"]<=prev["first"]<x["received_s"] for x in s["fit"])
        name="replay" if replay else "fit" if fit else "remaining"
        rows.setdefault(name,[]).append((seq,lag,overrun,gap,prev["last"]-prev["first"]))
    drift=a[-1]["first"]-a[-1]["expected"]
    initial=a[0]["first"]-start
    end_debt=initial+sum(x[1] for records in rows.values() for x in records)
    check(abs(drift-end_debt)<1.e-5,"debt_mismatch")
    check(len(rows["replay"])==630,"wrong_replay_quota")
    print("initial / drift (ms)",round(initial*1000.,4),round(drift*1000.,4))
    print("group, n, launch_lag_sum_ms, overrun_sum_ms, other_gap_sum_ms, median_span_ms, >1ms")
    for name,records in rows.items():
        print(name,len(records),*[round(sum(r[i] for r in records)*1000.,3) for i in (1,2,3)],
              round(statistics.median(r[4] for r in records)*1000.,3),
              sum(r[1]>.001 for r in records))
    print("worst texture gaps (ms): seq, gap, source_start_gap, host_to_last, decode, accept, draw")
    for gap,i in sorted(((v-u,i) for i,(u,v) in enumerate(zip(output,output[1:]),1)),reverse=True)[:4]:
        f=images[i]
        stages=(gap,source[i]-source[i-1],f["complete"]-source[i],
                f["decoded"]-f["complete"],f["accepted"]-f["decoded"],f["delivered"]-f["accepted"])
        print(i+1,*[round(1000.*q,3) for q in stages])


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("run",nargs="+")
    for r in parser.parse_args().run:
        investigate(r)
