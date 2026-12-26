"""Locate real losses and bound recovery in a sealed E99 workstation receipt.

A browser gap can come from missing input, skipped analysis or skipped drawing.
We report these separately and never infer a cuboid from a pair of observed
faces. The event clock starts on FIRST GOOD post-gap input, not last output.
"""
import argparse
from bisect import bisect_right
import math
import re

from dev_roll import OUT, np, read, require
from dev_pixels import RESULTS, get, sha
import verify_chain
from geometry_v11.v19.throughput import window

MASK = (1 << 32)-1


def relative(rows, origin):
    out = []
    prev = -1
    for stamp, key, *_ in rows:
        x = (key-origin) & MASK
        require(prev < x < (1 << 31) and math.isfinite(stamp), "replay or out of order")
        out.append(x)
        prev = x
    return out


def event_summary(events):
    # Do not silently drop censored/overlapping episodes from the denominator.
    t = [e["ms"] for e in events if e.get("ms") is not None]
    return dict(events=len(events), recovered=len(t),
                by_100ms=sum(a <= 100 for a in t), by_250ms=sum(a <= 250 for a in t),
                censored=len(events)-len(t),
                recovered_p50_p95_max_ms=np.round(np.percentile(t,[50,95,100]),3).tolist() if t else None)


def after_breaks(rows, observed, begin, end):
    """Recover the same class only, while the post-gap segment stays continuous.

    If another gap intervenes, the first gap remains censored. Background
    changes and moving targets are NOT excluded. Presence is measured on the
    current exposure, without attributing a causal reason to a withdrawal.
    """
    out = []
    pending = None
    last = None
    for stamp, key, *_ in rows:
        if stamp < begin:
            continue
        if stamp >= end:
            break
        if last is not None:
            gap = (key-last) & MASK
            require(0 < gap < (1<<31), "bad ID order")
            if gap != 1:
                pending = None
                if last in observed:
                    pending = (dict(skipped=gap-1, ms=None),stamp)
                    out.append(pending[0])
        if key in observed and pending is not None:
            rec, start = pending
            rec["ms"] = round(1000.*(stamp-start),4)
            pending = None
        last = key
    return event_summary(out)


def skipped(rx, analysed, drawn):
    """Attribute every unshown ID strictly between adjacent paints, once."""
    origin = rx[0][1]
    r, a, d = (relative(k,origin) for k in (rx,analysed,drawn))
    require(set(d) <= set(a) <= set(r), "unknown frame")
    events = []
    for index, (x,y) in enumerate(zip(d,d[1:])):
        interval = (drawn[index+1][0]-drawn[index][0])*1000.
        require(interval>=0., "draw time")
        # Both endpoints are present. (x,y] always contains the next drawn ID.
        nr = bisect_right(r,y)-bisect_right(r,x)
        na = bisect_right(a,y)-bisect_right(a,x)
        require(1 <= na <= nr <= y-x, "inconsistent span")
        if y-x > 1 or interval>50.:
            events.append(dict(previous=(x+origin)&MASK, next=(y+origin)&MASK,
                ms=round(interval,3), rx_missing=y-x-nr, analysis_skip=nr-na, render_skip=na-1))
    counts = {k:sum(e[k] for e in events) for k in ("rx_missing","analysis_skip","render_skip")}
    require(sum(counts.values())==d[-1]-d[0]+1-len(d),"telescope")
    return dict(**counts, gaps_above_50ms=sum(e["ms"]>50 for e in events),
                worst=sorted(events,key=lambda r:-r["ms"])[:3])


def transport(view):
    x=view.get("transport")
    if not x:
        return None
    a,b=x["begin"],x["end"]
    result={}
    for k in ("requests","headers","bodies","empty","resets","failed","cancelled",
              "headerTimeouts","bodyTimeouts","withdrawn","discarded"):
        require(type(a[k]) is int and type(b[k]) is int and 0 <= a[k] <= b[k], "HTTP counters")
        result[k]=b[k]-a[k]
    for k in ("maxHeaderMs","maxBodyMs"):
        require(math.isfinite(b[k]) and 0 <= a[k] <= b[k], "HTTP peak")
        result["session_"+k]=round(b[k],3)
    return result

def breakdown(trace, item, original):
    check = verify_chain.score(item, trace)
    require(check["stages"] == original["stages"] and check["sensor_hz"] == original["sensor_hz"],
            "measurement ledger mismatch")
    v=item["trace"]
    t0,q0,_=verify_chain.align(v["before"],trace["begin"])
    t1,q1,_=verify_chain.align(v["after"],trace["begin"])
    scale=(q1-q0)/(t1-t0)
    begin=q0+scale*(v["start"]/1000.-t0)
    end=begin+scale*v["duration"]/1000.
    drawn=list(zip((t/1000. for t in v["times"]),v["ids"],strict=True))
    rx, work=trace["rx"],trace["analysed"]
    duration=v["duration"]/1000.
    flow=skipped(rx,work,drawn)
    counter=check["exposure_flow"]
    require((flow["rx_missing"],flow["analysis_skip"],flow["render_skip"])==
            (counter["missing_before_accept"],counter["skipped_analysis"],counter["skipped_render"]),
            "gap counts differ from signed report")
    worst={name:window([x[0] for x in rows],a,b,1.)["min_count"]
           for name,rows,a,b in (("rx",rx,begin,end),("analysis",work,begin,end),
                                 ("browser",drawn,0.,duration))}
    if v.get("cloud"):
        points=[t for (t,k),(_,n,_) in zip(drawn,v["cloud"]["draws"],strict=True) if n]
        worst["browser_cloud"]=window(points,0.,duration,1.)["min_count"]
    classes={}
    for dataset, field in (("cuboid","models"),("facets","facets")):
        if field in v and dataset in trace:
            state={r[1] for r in trace[dataset]}
            shown=set(v[field])
            classes[dataset]=dict(
                received_gap=after_breaks(rx,state,begin,end),
                analysis_gap=after_breaks(work,state,begin,end),
                display_gap=after_breaks(drawn,shown,0.,duration),
                displayed=len(shown), total=len(drawn))
    return dict(view=v["view"], seconds=duration, worst_second=worst,
                between_draws=flow, recovery=classes, transport=transport(v))


def examine(name):
    require(re.fullmatch(r"chain_\d{8}_\d{6}_\d{6}\.json",name),"qualified chain required")
    seal=read(name)
    require(re.fullmatch(r"contest_\d{8}_\d{6}_\d{6}",seal["station"])
            and re.fullmatch(r"browser_\d{17}\.json",seal["browser"]), "bad receipt references")
    path=RESULTS/seal["station"]
    src=OUT/seal["browser"]
    require(path.resolve(strict=True)==path and src.resolve(strict=True)==src, "indirect")
    for f, code in ((src,seal["source"]),(path/"summary.json",seal["station_proof"]),
                    (path/"start.json",seal["start"])):
        require(f.resolve(strict=True)==f and sha(f)==code,"changed sources")
    summary=get(path/"summary.json")
    trace=path/"trace.json"
    require(trace.resolve(strict=True)==trace and sha(trace)==summary["trace"] and
            not summary["failure"] and not summary["stored_images"],"unverifiable log")
    data=get(trace)
    reports=[breakdown(data,x,y) for x,y in zip(get(src)["views"],seal["measured"],strict=True)]
    return reports


if __name__=="__main__":
    import json
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chains",nargs="+")
    args=parser.parse_args()
    for name in args.chains:
        print(name,json.dumps(examine(name),allow_nan=False,separators=(",",":")))
