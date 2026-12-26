"""Account for every missing exposure between distinct browser paints.

Loss attribution uses frame IDs, never unmatched PC time bins. Driver counters
and available RAM are interval samples, not proof that a device or process is
at fault. Neither this diagnostic nor any histogram changes a rate result.
"""
import argparse
from bisect import bisect_left, bisect_right
from pathlib import Path
from statistics import median

import dev_roll as d
import sustain_check as gate

MASK = (1 << 32)-1
SIGNS = ("not_received","not_analysed","not_painted")


def losses(ids, rx, pc):
    """Input lists are in capture order and can cross uint32 rollover."""
    for stream in (ids,rx,pc):
        d.require(stream and all(type(i) is int and 0 <= i <= MASK for i in stream), "frame ID")
    base = ids[0]
    def seq(stream):
        values = [((k-base+(1<<31))&MASK)-(1<<31) for k in stream]
        d.require(all(a < b for a,b in zip(values,values[1:])), "backward ID")
        return values
    frame,wire,done = map(seq,(ids,rx,pc))
    d.require(set(frame)<=set(done)<=set(wire), "unbound observation")
    for a,b in zip(frame,frame[1:]):
        source = b-a-1
        usable = bisect_left(wire,b)-bisect_right(wire,a)
        choices = bisect_left(done,b)-bisect_right(done,a)
        yield dict(not_received=source-usable, not_analysed=usable-choices, not_painted=choices)


def context(samples, start, end):
    # Never attribute a counters' difference across a boundary to this gap.
    inside = [s for s in samples if start <= s[0] <= s[1] <= end]
    if not inside:
        return dict(samples=0)
    available = [s[7]/1048576 for s in inside]
    return dict(samples=len(inside), min_mib=round(min(available),2),
                median_mib=round(median(available),2), max_mib=round(max(available),2),
                cpu_median_pct=round(median(s[6] for s in inside),2),
                discarded=(inside[-1][4]-inside[0][4] if len(inside)>1 else None),
                covered_ms=round((inside[-1][0]-inside[0][1])*1000.,2) if len(inside)>1 else 0.)


def collect(trace, view, wire, report):
    t0,q0,e0 = gate.chain.align(view["before"],trace["begin"])
    t1,q1,e1 = gate.chain.align(view["after"],trace["begin"])
    d.require(q1>q0 and t1>t0 and len(wire)>1 and all(len(s)==8 for s in wire),
              "missing time base or load samples")
    def host(milliseconds):
        return q0+(q1-q0)*((view["start"]+milliseconds)*.001-t0)/(t1-t0)
    margin = max(e0,e1)+.00035
    frames = view["ids"]
    points = view["times"]
    d.require(len(points)==len(frames)>=2 and all(t<=u for t,u in zip(points,points[1:])),
              "animation clock")
    received = {r[1]:r[0] for r in trace["rx"]}
    ready = {r[1]:r[0] for r in trace["analysed"]}
    facets = {r[1] for r in trace["facets"]}
    misses = losses(frames, list(received), list(ready))
    rows = []
    totals = dict.fromkeys(SIGNS,0)
    count = 0
    for i,row in enumerate(misses):
        for k in SIGNS:
            totals[k] += row[k]
        if sum(row.values()):
            count += 1
        ms = points[i+1]-points[i]
        if ms < 100.:
            continue
        first, last = frames[i],frames[i+1]
        # Frame intervals are half-open in time only for host telemetry.
        # Frame-loss attribution always excludes the two painted endpoints.
        span = (last-first)&MASK
        d.require(0<span<=100000, "unsupported trace gap")
        n = [((first+k)&MASK) for k in range(1,span)]
        lag = [1000.*(ready[x]-received[x]) for x in n if x in ready]
        stats = context(wire,host(points[i])+margin,host(points[i+1])-margin)
        rows.append(dict(row,start_s=round(points[i]*.001,6),ms=round(ms,3), skipped=span-1,
                         processed=len(lag), processed_facets=sum(x in facets for x in n),
                         analysis_age_ms=d.summary(lag), load=stats))
    f = report["exposure_flow"]
    d.require([totals[k] for k in SIGNS]==[f["missing_before_accept"],f["skipped_analysis"],
              f["skipped_render"]] and ((frames[-1]-frames[0])&MASK)+1 == sum(totals.values())+len(frames),
              "flow mismatch")
    longest = sorted(rows,key=lambda r:r["ms"],reverse=True)
    return dict(scope="between_paints",total=totals,intervals_with_holes=count,
                gaps_over_or_equal_100ms=longest, head_ms=round(points[0],3),
                tail_ms=round(view["duration"]-points[-1],3),margin_ms=round(margin*1000.,4))


def case(name):
    trial = gate.adjudicate(name)
    frozen = d.read(name)
    d.require(gate.sha(d.path(name))==trial["source"], "changed source")
    base = gate.RESULTS/frozen["station"]
    trace = gate.file(base/"trace.json",gate.file(base/"summary.json",frozen["station_proof"])["trace"])
    browser = gate.file(d.path(frozen["browser"]),frozen["source"])["views"][0]["trace"]
    wire = gate.file(d.path(frozen["wire"]),frozen["wire_sha"])["samples"]
    result = collect(trace,browser,wire,frozen["measured"][0])
    return trial, result


def main(names):
    rows = [case(name) for name in names]
    cohort = gate.cohort([r for r,_ in rows])
    for trial, result in rows:
        h = result["gaps_over_or_equal_100ms"]
        print(trial["name"],result["total"],"gaps",len(h), "worst",h[:1])
    d.save("stall_audit",dict(trials=rows,cohort=cohort,physical_screen=False,
           accuracy_verified=False,script=gate.sha(Path(__file__)),adjudicator=gate.sha(Path(gate.__file__))))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("names",nargs="+")
    main(p.parse_args().names)
