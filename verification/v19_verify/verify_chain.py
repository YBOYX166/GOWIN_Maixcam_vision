"""Reconcile a local physical trial with its headless browser in the same interval."""
import argparse
import re
from pathlib import Path

from dev_roll import OUT, require, save, np
from dev_pixels import RESULTS, get, sha
from geometry_v11.v19.throughput import distinct
import wire_watch
import panel_watch
from flow_account import account
import spatial_audit


def align(series, start):
    # A monotonic server timestamp must lie between the two browser samples.
    # The best RTT and its half-width bound transport jitter at each anchor.
    require(len(series) >= 4 and all(r[1] >= r[0] and r[3] == start for r in series),
            "different station clock")
    a, b, q, _ = min(series, key=lambda r:r[1]-r[0])
    return .0005*(a+b), q, .0005*(b-a)


def cloud_rate(v, rows, metric):
    """Count only distinct exposures whose chosen cloud contained projected samples."""
    modes={"depth-xyz":("xyz",False),"depth-full":("full",False),
           "xyz":("xyz",True),"full":("full",True)}
    cloud=v.get("cloud")
    if v["view"] not in modes:
        require(cloud is None, "unexpected cloud source")
        return None
    scene,side = modes[v["view"]]
    require(cloud and cloud["scene"]==scene and cloud["standalone"] is side, "cloud layout mismatch")
    populated, points = [], []
    for (t,i), (frame,n,support) in zip(rows,cloud["draws"],strict=True):
        require(type(n) is int and frame==i and n>=0, "wrong frame or sample count")
        if scene=="xyz":
            require(type(support) is int and n<=support<=12792,"invalid chip support")
        else:
            require(support is None and n<=320*240,"unexpected source for full scene")
        if n:
            populated.append((t,i))
        points.append(n)
    metric["browser_cloud"]=distinct(populated,0.,v["duration"]/1000.)
    return dict(source={"full":"Q6_stride2","xyz":"FPGA_XYZ_dual_axis"}[scene],
                standalone=side, empty=len(rows)-len(populated),
                projected_samples_p0_p50_p95_max=np.percentile(points,[0,50,95,100]).tolist())


def browser_geometry(v):
    """An absent legacy channel is unknown. An instrumented empty channel is zero."""
    if "facets" not in v:
        return
    drawn = set()
    for name in ("ids","facets","poses","models"):
        ids = v.get(name)
        require(isinstance(ids,list) and all(type(i) is int and 0<=i<1<<32 for i in ids)
                and len(set(ids))==len(ids), "invalid browser geometry IDs")
        if name=="ids":
            continue
        group = set(ids)
        require(group.isdisjoint(drawn) and ids==[i for i in v["ids"] if i in group],
                "mixed or stale browser geometry")
        drawn.update(group)
    require(v["view"] not in ("xyz","full") or not v["facets"],
            "standalone cloud cannot paint facets")


def facet_rate(v, trace, rows, models, poses, a, b, metric):
    require(("facets" in trace)==("facets" in v),"incompatible facet instrumentation")
    if "facets" not in trace:
        return
    browser_geometry(v)
    observed = trace["facets"]
    require(all(type(row[1]) is int and 0<=row[1]<1<<32
                for k in ("rx","analysed","cuboid","pose") for row in trace.get(k,())),
            "invalid station geometry IDs")
    require(isinstance(observed,list) and all(isinstance(r,(tuple,list)) and len(r)==2
            and type(r[0]) in (float,int) and type(r[1]) is int and 0<=r[1]<1<<32 for r in observed),
            "invalid facet trace")
    ids = {i for _,i in observed}
    require(len(ids)==len(observed) and ids.isdisjoint(models) and ids.isdisjoint(poses)
            and [(t,i) for t,i in observed]==[(t,i) for t,i in trace["analysed"] if i in ids],
            "stale or mixed facet identity")
    painted = set(v["facets"])
    # The raw layout suppresses the eye annotation. Its auxiliary 3D panel
    # may withhold a clipped projection. Standalone clouds never paint it.
    require(painted<=ids and (v["view"] in ("raw","xyz","full") or
            v["facets"]==[i for _,i in rows if i in ids]), "facet lost or invented in client")
    metric["live_facets"]=distinct(observed,a,b)
    metric["browser_facets"]=distinct([(t,i) for t,i in rows if i in painted],0.,v["duration"]/1000.)
    require(not metric["live_facets"]["repeated"] and not metric["live_facets"]["reversed"],
            "facet ordering fault")


def facet_totals(trace, report):
    """Session-wide counters cover startup too. Do not compare to a cropped view."""
    if "facets" not in trace:
        require("live_facets" not in (report.get("profile") or {}),"missing facet trace")
        return
    solid = report["solids"]
    sources = [solid["states"].get("facets",0),solid["counts"].get("facet_frames",0)]
    if report.get("surface_lane") is not None:
        sources.append(report["surface_lane"]["counts"].get("facet_preview",0))
    require(all(type(n) is int and n==len(trace["facets"]) for n in sources),
            "facet session totals disagree")


def score(item, trace, counters=None, panel=None):
    v = item["trace"]
    summary = item["summary"]
    require(not v["mismatched"] and not v["errors"] and v["ids"]
            and v["view"] == summary["view"] and v["duration"] >= 10000,
            "invalid browser trial")
    u0, q0, e0 = align(v["before"],trace["begin"])
    u1, q1, e1 = align(v["after"],trace["begin"])
    require(u1 > u0 and q1 > q0 and abs(q1-q0-u1+u0)<.05, "clock discontinuity")
    def to_host(t):
        return q0+(q1-q0)*(t-u0)/(u1-u0)
    a = to_host(v["start"]/1000.)
    b = to_host((v["start"]+v["duration"])/1000.)
    uncertainty = max(e0,e1)+.00035
    require(trace["begin"] <= a < b <= trace["end"] and max(e0,e1)<.02,
            "window outside the common run")
    received = {i:(t,tick,crc) for t,i,tick,crc,_,_ in trace["rx"]}
    updates = {i:t for t,i in trace["analysed"]}
    models = {i:t for t,i in trace["cuboid"]}
    poses = {i:t for t,i in trace.get("pose",[])}
    require(len(poses)==len(trace.get("pose",[])) and poses.keys().isdisjoint(models)
            and all(updates.get(i)==t for i,t in poses.items()), "pose identity fault")
    require(("pose" in trace)==("poses" in v),"incompatible pose instrumentation")
    require(len(received)==len(trace["rx"]) and len(updates)==len(trace["analysed"])
            and set(updates)<=set(received) and len(models)==len(trace["cuboid"])
            and all(updates.get(i)==t for i,t in models.items()), "invalid frame IDs")
    seen = set()
    latency = []
    handoff = []
    rows = []
    for t,i,key in zip(v["times"],v["ids"],v["keys"],strict=True):
        require(i not in seen and i in updates, "duplicate frame or unknown analysis")
        seen.add(i)
        t_rx,tick,crc = received[i]
        require(key == "%08x-%016x-%08x"%(i,tick,crc), "JS, compute and hardware stamp do not match")
        when = to_host((v["start"]+t)/1000.)
        require(t_rx <= updates[i] <= when+uncertainty and a <= when < b, "negative latency")
        latency.append(1000.*(when-t_rx))
        handoff.append(1000.*(when-updates[i]))
        rows.append((t/1000.,i))
    desktop = distinct(rows, 0., v["duration"]/1000.)
    require(desktop["count"] == summary["frames"] and not desktop["reversed"] and
            desktop["min_count"] == summary["min10"], "browser count mismatch")
    metric = {}
    for dest,signal in (("rx","rx"),("analysis","analysed"),("live_cuboid","cuboid")):
        metric[dest]=distinct([(r[0],r[1]) for r in trace[signal]],a,b)
        require(not metric[dest]["repeated"] and not metric[dest]["reversed"], "identity fault")
    metric["browser"]=desktop
    facet_rate(v,trace,rows,models,poses,a,b,metric)
    if "poses" in v:
        require(v["poses"]==[i for _,i in rows if i in poses], "pose lost or invented in client")
        metric["live_pose"]=distinct(trace["pose"],a,b)
        require(not metric["live_pose"]["repeated"] and not metric["live_pose"]["reversed"],
                "pose ordering fault")
        metric["browser_pose"]=distinct([(t,i) for t,i in rows if i in poses],0.,v["duration"]/1000.)
    # Older clients didn't report whether the model was actually drawn.
    # Preserve that as unknown instead of inferring presentation from Python.
    if "models" in v:
        require(v["models"]==[i for _,i in rows if i in models], "cuboid lost or invented in client")
        metric["browser_cuboid"]=distinct([(t,i) for t,i in rows if i in models],
                                           0., v["duration"]/1000.)
    alerts = [r[5] for r in trace["rx"] if a<=r[0]<b]
    commits = [r[4] for r in trace["rx"] if a<=r[0]<b]
    require(2<=len(commits) and min(alerts)>=0. and max(alerts)<=50., "late or missing hardware alert")
    def quantile(data):
        return np.percentile(data,[50,95,99,100]).round(3).tolist()
    ticks = [r for r in trace["rx"] if a<=r[0]<b]
    elapsed = (ticks[-1][2]-ticks[0][2])&0xffffffffffffffff
    require(0<elapsed<1<<63 and trace["frequency_hz"]==27000000,"invalid clock")
    rate = trace["frequency_hz"]*((ticks[-1][1]-ticks[0][1])&0xffffffff)/elapsed
    scene=cloud_rate(v,rows,metric)
    spatial=spatial_audit.measure(v,trace,rows,metric)
    required=["rx","analysis","browser"]
    stream_floor=min(metric[k]["min_count"] or 0 for k in required)
    if scene:
        required.append("browser_cloud")
    limit = min(metric[k]["min_count"] or 0 for k in required)
    client = {}
    if v.get("client"):
        samples = np.asarray(v["client"], dtype="f8")
        require(samples.shape == (len(rows),5) and np.isfinite(samples).all() and
                np.min(samples) >= -.01, "bad client phase timing")
        client = dict(zip(("host_age", "read_body", "verify", "wait_paint", "paint"),
                          np.percentile(samples, [50,95,99,100], axis=0).T.round(3).tolist()))
    funnel=account(received,updates,[i for _,i in rows],panel[2] if panel else None)
    lead, headers = v.get("lead", False), v.get("headerReads", 0)
    require(type(lead) is bool and type(headers) is int and
            (v.get("pipeline") and not v["thread"] and headers > 0 if lead else headers == 0),
            "inconsistent browser header trace")
    return dict(view=v["view"], worker=v["thread"], pipeline=v.get("pipeline", False), client_ms=client,
                lead=lead, header_schedules=headers,
                exposure_flow=funnel,
                stages=metric, sensor_hz=round(rate,5),cloud=scene, spatial=spatial,
                entry=v.get("entry"), strict_gt40=limit>400,
                stream_floor_count_10s=stream_floor,
                nic=wire_watch.inside(counters,a,b,trace["rx"]) if counters else None,
                panel=panel_watch.compare(panel,a,b,trace["rx"],seen) if panel else None,
                rx_to_animation_ms=quantile(latency), server_to_animation_ms=quantile(handoff),
                hardware_commit_ms=quantile(commits), hardware_alert_ms=quantile(alerts),
                anchor_uncertainty_ms=round(1000.*uncertainty,4),
                nominal_10min=v["duration"]>=600000, min_300=limit>=300, min_400=limit>=400,
                stale_animation_callbacks=v["stale"], physical_screen_confirmation=False,
                metric_accuracy_proof=False)


def check_lane(start, report):
    lane = report.get("surface_lane")
    require((lane is not None) == bool(start.get("split_surface")), "surface mode mismatch")
    if lane is None:
        return
    counts, commits = lane["counts"], lane["committed"]
    require(start["chart"] and start["refinement"] == "refine" and
            all(type(n) is int and n >= 0 for row in (counts,commits) for n in row.values()),
            "invalid split surface")
    frames, submitted = counts["frames"], counts.get("submitted",0)
    paired, discarded = counts.get("paired",0), counts.get("discarded",0)
    boxes = counts.get("cuboid_priority",0)
    require(frames == report["totals"]["analysed"] == sum(commits.values())
            and boxes == report["totals"].get("solids",0)
            and counts.get("paired_face",0) == report["totals"].get("faces",0) <= paired
            and counts.get("paired_position",0) <= paired + boxes <= frames
            and submitted == counts.get("completed",0) == paired+discarded <= frames
            and counts.get("discarded_position",0) <= discarded
            and counts.get("discarded_face",0) <= discarded,
            "unreconciled surface exposure")
    return lane


def run(station, browser, wire=None, panel=None):
    require(re.fullmatch(r"contest_\d{8}_\d{6}_\d{6}",station)
            and re.fullmatch(r"browser_\d{17}\.json",browser), "session names")
    d, f = RESULTS/station, OUT/browser
    require(d.resolve(strict=True)==d and f.resolve(strict=True)==f,"redirected proof")
    src, start, report, data = get(d/"trace.json"),get(d/"start.json"),get(d/"summary.json"),get(f)
    require(start.get("trial19") and not start["history"] and start["registered"]
            and not report["failure"] and sha(d/"trace.json")==report["trace"]
            and report["totals"]["received"]==report["complete"]==len(src["rx"])
            and report["totals"]["analysed"]==len(src["analysed"])
            and report["totals"].get("solids",0)==len(src["cuboid"])
            and not report["totals"].get("bad_clock") and not report["stored_images"]
            and not report["totals"].get("late_alerts") and not report["totals"].get("loc_errors")
            and not data["scriptErrors"] and data["mode"]=="isolated-headless-animation-frame"
            and not data["images"] and data["views"], "unproven station run")
    evidence=RESULTS/start["trial19"]/"summary.json"
    require(start["binding"]["receive_proof"]==sha(evidence) and get(evidence)["hardware_matches"],
            "missing serial and data proof")
    facet_totals(src,report)
    counters=wire_watch.load(wire,station,browser) if wire else None
    witness=panel_watch.load(panel,station,browser) if panel else None
    values=[score(v,src,counters,witness) for v in data["views"]]
    for v in values:
        print(v["view"],"sensor",v["sensor_hz"],
              *[f'{k} {val["average_hz"]}/{val["min_count"]}' for k,val in v["stages"].items()],
              "last UDP -> browser callback ms P50 P95 P99 max",v["rx_to_animation_ms"],
              "clock ±",v["anchor_uncertainty_ms"])
        if v["cloud"]:
            print("Projected samples", v["cloud"])
        print("Frame ID accounting between the first and last draw",v["exposure_flow"])
        if v["nic"]:
            print("NIC interior",v["nic"])
        if v["panel"]:
            print("Panel counters and paired IDs",v["panel"])
    rec=report["receiver"]
    health={k:rec.get(k,0) for k in ("late","recoveries","rebinds","max_lag_ms")}
    health.update(omitted=rec.get("relay",{}).get("omitted",0),missing=report["totals"].get("missing",0))
    lane=check_lane(start,report)
    if lane is not None:
        health["surface_lane"]=lane
    if "fragment_gaps" in rec:
        health["fragment_gaps"]=rec["fragment_gaps"]
        health["wire_events"]=report["wire"]
    print("Entire receiver session, including warm-up",health)
    return save("chain", dict(station=station,browser=browser,health=health,
                             tool=sha(Path(__file__)),spatial_tool=sha(Path(spatial_audit.__file__)),
                             source=sha(f),
                             station_proof=sha(d/"summary.json"),start=sha(d/"start.json"),
                             wire=wire,wire_sha=sha(OUT/wire) if wire else None,
                             panel=panel,panel_sha=sha(OUT/panel) if panel else None,measured=values))


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("station")
    p.add_argument("browser")
    p.add_argument("--wire")
    p.add_argument("--panel")
    run(**vars(p.parse_args()))
