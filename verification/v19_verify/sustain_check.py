"""Independent read-only adjudication of three separate full display trials.

The additional one-second distribution measures the duration of *possible
start times*, not the proportion of non-overlapping bins. The pass decision
uses the exact minimum over all 10-second half-open windows, including the
two endpoints. No measurement, HDMI or driver settings are changed here.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re

import dev_roll as d
import verify_chain as chain
import panel_watch
import wire_watch
from dev_pixels import RESULTS, get, sha
from geometry_v11.v19.throughput import window
from selection import bench_failures


NS = 1_000_000_000
STAGES = ("rx", "analysis", "browser", "browser_cloud")


def continuity(times, start, end, width, floor):
    """Fraction of candidate starts that see >= floor distinct frames."""
    d.require(0 < width < end-start and type(floor) is int and floor > 0, "window spec")
    d.require(all(math.isfinite(t) for t in times), "invalid times")
    w, span = round(width*NS), round((end-start)*NS)
    points = [round((t-start)*NS) for t in times if start <= t < end]
    reach = span-w
    d.require(reach>0 and w>0 and all(a<=b for a,b in zip(points,points[1:])), "clock order")
    jumps = Counter()
    hits = sum(t<w for t in points)
    low = hits
    for t in points:
        if 0 <= t-w < reach:
            jumps[t-w] += 1
        if t < reach:
            jumps[t] -= 1
    bad = peak = run = previous = 0
    # A frame at the left edge still counts, one at the right edge does
    # not. At coincident crossings apply both changes as a single event.
    for t in sorted([*jumps, reach]):
        if hits < floor:
            bad += t-previous
            run += t-previous
            peak = max(run, peak)
        elif t > previous:
            run = 0
        hits += jumps[t]
        low = min(low, hits)
        previous = t
    official = window(times, start, end, duration=width)
    d.require(official["min_count"]==low, "independent sliding counts disagree")
    return dict(floor=low, required=floor, pass_all=bool(low>=floor),
                fraction=round(1.-bad/reach,8), longest_bad_starts_ms=round(peak/1.e6,3))


def checksum(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,allow_nan=False,
                          separators=(",",":")).encode("ascii")).hexdigest()


def file(path, expected):
    d.require(path.resolve(strict=True)==path and sha(path)==expected, "changed evidence")
    return get(path)


def adjudicate(name):
    d.require(re.fullmatch(r"chain_[0-9]{8}_[0-9]{6}_[0-9]{6}\.json", name),"receipt")
    frozen = d.read(name)
    station, browser = frozen["station"], frozen["browser"]
    d.require(re.fullmatch(r"contest_[0-9]{8}_[0-9]{6}_[0-9]{6}",station)
              and re.fullmatch(r"browser_[0-9]{17}\.json",browser), "session")
    base = RESULTS/station
    start = file(base/"start.json", frozen["start"])
    summary = file(base/"summary.json", frozen["station_proof"])
    trace = file(base/"trace.json", summary["trace"])
    paints = file(d.path(browser), frozen["source"])
    d.require(len(paints["views"]) == len(frozen["measured"]) == 1 and not paints["scriptErrors"]
              and not paints["images"] and paints["mode"]=="isolated-headless-animation-frame"
              and not start["history"] and start["registered"] and not summary["failure"]
              and not summary["stored_images"] and start["split_surface"] and start["chart"]
              and start["temporal_guard"] and start["refinement"]=="refine", "station profile")
    d.require(frozen["tool"]==sha(Path(chain.__file__))
              and frozen["spatial_tool"]==sha(Path(chain.spatial_audit.__file__)), "different scorer")
    bind = start["binding"]
    d.require(bind["capture_class"]==42 and bind["epoch"]==99
              and re.fullmatch(r"proof19_\d{8}_\d{6}_\d{6}", start["trial19"]), "sensor binding")
    proof = file(RESULTS/start["trial19"]/"summary.json", bind["receive_proof"])
    d.require(proof["hardware_matches"] and proof["matched"]==proof["validated"]>=120
              and proof["binding"]["bit"]==bind["bit"] and not proof["hardware_errors"],"input proof")
    for kind in ("panel", "wire"):
        path = d.path(frozen[kind])
        d.require(sha(path)==frozen[kind+"_sha"], "mismatched telemetry")
    panel = panel_watch.load(frozen["panel"],station,browser)
    wire = wire_watch.load(frozen["wire"],station,browser)
    d.require(len(trace["rx"])==summary["totals"]["received"]==summary["complete"]
              and len(trace["analysed"])==summary["totals"]["analysed"]
              and len(trace["cuboid"])==summary["totals"].get("solids",0)
              and not any(summary["totals"].get(k) for k in ("bad_clock","late_alerts","loc_errors")),
              "source alarms or count mismatch")
    chain.facet_totals(trace,summary)
    report = chain.score(paints["views"][0],trace,wire,panel)
    d.require(checksum(report)==checksum(frozen["measured"][0]), "changed score")
    d.require(report["view"]=="depth-xyz" and report["lead"] and report["pipeline"]
              and report["cloud"] and report["spatial"] is not None,"missing a presentation channel")
    health = frozen["health"]
    receiver = summary["receiver"]
    d.require(all(health[k] == receiver.get(k,0) for k in ("late","recoveries","rebinds"))
              and health["omitted"] == receiver.get("relay",{}).get("omitted",0)
              and health["surface_lane"]==chain.check_lane(start,summary), "health")
    v = paints["views"][0]["trace"]
    t0,q0,_ = chain.align(v["before"],trace["begin"])
    t1,q1,_ = chain.align(v["after"],trace["begin"])
    def on_host(t):
        return q0+(q1-q0)*(t-t0)/(t1-t0)
    a,b = (on_host(t/1000.) for t in (v["start"],v["start"]+v["duration"]))
    seconds = v["duration"]/1000.
    paints = [x/1000. for x in v["times"]]
    cloud = [t for t,(_,n,_) in zip(paints,v["cloud"]["draws"],strict=True) if n]
    cadence = {}
    for key,times,left,right in (("rx",[r[0] for r in trace["rx"]],a,b),
             ("analysis",[r[0] for r in trace["analysed"]],a,b),
             ("browser",paints,0.,seconds), ("browser_cloud",cloud,0.,seconds)):
        ten = continuity(times,left,right,10.,401)
        one = continuity(times,left,right,1.,40)
        old = report["stages"][key]
        d.require(not old.get("repeated") and not old.get("reversed")
                  and ten["floor"]==old["min_count"],"stage count disagreement")
        cadence[key] = dict(fps=old["average_hz"],ten=ten,one=one)
    strict = all(x["ten"]["pass_all"] for x in cadence.values())
    d.require(report["strict_gt40"]==strict, "strict floor")
    issues = bench_failures(report,health)
    valid = (report["nominal_10min"] and seconds>=600 and not issues and strict
             and 41.8 <= report["sensor_hz"] <= 42.2 and report["panel"]["internal_ok"]
             and report["panel"]["all_match"] and not report["cloud"]["empty"])
    return dict(source=sha(d.path(name)),name=name,station=station,browser=browser,
                transport=bind["transport"],implementation=checksum([bind,start["files"]]),
                record=checksum([frozen["source"],summary["trace"]]),
                first=report["exposure_flow"]["first"], last=report["exposure_flow"]["last"],
                host_begin=a, host_end=b, new_frames=report["stages"]["browser"]["count"],
                cadence=cadence, sensor_hz=report["sensor_hz"], seconds=seconds, errors=issues,
                driver_discards=report["nic"]["driver_discards"],
                facets=report["stages"]["xyz_facets"]["count"],
                closed=report["stages"]["xyz_cuboid"]["count"], passes_600=bool(valid))


def cohort(rows):
    d.require(1<=len(rows)<=12, "trial count")
    for key in ("source", "name", "browser","station","record"):
        d.require(len({x[key] for x in rows})==len(rows),"reused run")
    d.require(len({x["implementation"] for x in rows})==1, "mixed build, clock or receiver")
    for a,b in zip(rows,rows[1:]):
        d.require(a["host_end"] < b["host_begin"] and
                  0 < ((b["first"]-a["last"])&0xffffffff) < (1<<31),
                  "trials overlap or not in device order")
    return dict(complete=len(rows), passes=sum(x["passes_600"] for x in rows),
                all_three_or_more=len(rows)>=3 and all(x["passes_600"] for x in rows))


def main(names):
    rows = [adjudicate(name) for name in names]
    result = cohort(rows)
    for r in rows:
        line = r["cadence"]["browser_cloud"]
        print(r["name"],r["transport"],r["new_frames"],line["fps"],
              line["ten"],"one second",line["one"],"issues",r["errors"])
    print(result)
    d.save("sustained",dict(rows=rows,**result,metric_accuracy=False,physical_screen=False,
                          script=sha(Path(__file__))))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("names", nargs="+")
    main(p.parse_args().names)
