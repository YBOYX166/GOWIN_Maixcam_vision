"""Recompute the offline gate from sealed timestamps, without the renderer.

Only reads named receipts under .sim_out/v20/cadence. No camera, board,
network, simulation data, NumPy, or GPU required.
"""
from argparse import ArgumentParser
from bisect import bisect_left
from hashlib import sha256
import json
import math
from pathlib import Path
import re

RUNS=Path(__file__).resolve().parents[3]/".sim_out/v20/cadence"
PERIOD=3024*750/94_400_000
STARTS=(11,836,1661)


def check(ok,why):
    if not ok:
        raise ValueError(why)


def read(run,name):
    check(re.fullmatch(r"20[0-9]{6}_[0-9]{6}_[0-9]{6}",run),"run_name")
    path=RUNS/run/(name+".json")
    check(path.resolve()==path and path.stat().st_size<=8*1024*1024,"path")
    data=path.read_bytes()
    return json.loads(data),sha256(data).hexdigest()


def scan(arrivals,start,stop,w):
    # Analyze each possible low count before the next new texture arrives.
    left=0
    low=len(arrivals)
    first=None
    candidates=[start+w]+[x for x in arrivals if x>=start+w]+[stop]
    for end in candidates:
        while left<len(arrivals) and arrivals[left]<end-w:
            left+=1
        n=bisect_left(arrivals,end)-left
        if n<low:
            low=n
            first=(round(end-w-start,6),round(end-start,6))
    return low,first


def inspect(run,*,failed_timing_control=False):
    s,identifier=read(run,"summary")
    t,digest=read(run,"trace")
    check(s["trace_hash"]==digest and s["unchanged"] is True,"unverified_trace")
    check(s["args"]["pilot"] is False and abs(s["source"]["period"]-PERIOD)<1.e-12,"timing")
    check(s["native"]["packets"]==s["source"]["count"]==4620960,"packets")
    check(s["native"]["unexpected"]==0 and s["join"]==dict(live=2500,matched=24,complete=3),"join")
    check(s["live"]["live"]==2500 and s["still"]["still"]==24,"decoder")
    spans=t["spans"]
    live=t["textures"]
    still=t["still"]
    check(len(spans)==len(live)==2500 and len(still)==24,"length")
    check(len(set(x["crc"] for x in live))==s["source_templates"]==49,"patterns")
    check([x["seq"] for x in still]==[k+j for k in STARTS for j in range(8)],"still_order")
    a=[x["first"] for x in spans]
    d=[x["delivered"] for x in live]
    start=s["source"]["start"]
    stop=max(s["source"]["stop"],d[-1]+1.e-8)
    check(stop-start>=2500*PERIOD-1.e-6 and a[0]>=start-1.e-6,"duration")
    check(all(y-x>=PERIOD-1.e-6 for x,y in zip(a,a[1:])),"period_compression")
    check(all(y>x for x,y in zip(d,d[1:])),"presentation_order")
    confirmed={}
    for i,x in enumerate(live,1):
        check(x["seq"]==i and x["tick"]==round(i*27000000*PERIOD),"capture")
        check(x["start"]>=a[i-1]-1.e-6 and x["start"]<=x["complete"]<=x["decoded"]
              <=x["accepted"]<=x["delivered"],"causal_chain")
        if x["valid"]:
            last=x["end"]
            check(last in [k+7 for k in STARTS] and not any(last<k<=i for k in STARTS)
                  and i<=2490 and last<i,"stale")
            confirmed.setdefault(str(last),i)
    mon=s["monitor"]
    check(len(confirmed)==3 and mon["confirmed"]==confirmed and mon["completed"] is True,"model")
    check(not mon["guide_error"] and mon["events"][-1]["phase"]=="complete","guide")
    check(mon["stale_confirmations"]==0 and not any(f["valid"] for f in live[-10:]),"stale")
    check(s["station"]["turns"]==s["station"]["modeled"]==3,"turns")
    if s["args"].get("defer"):
        check(len(s["merge"])==1 and s["merge"][0]["confirmed_on"]==
              mon["events"][-1]["confirmed_on"],"wrong_merge")
        if "selected_proofs" in s:
            accepted=[f["seq"] for f in live if f["selected"]]
            check(len(accepted)==s["selected_proofs"]>0 and
                  accepted[0]>s["merge"][0]["confirmed_on"] and
                  accepted==list(range(accepted[0],2491)) and
                  all(f["valid"] and f["end"]==1668 for f in live if f["selected"]),
                  "disappeared_selection")
            history=s["historical"]
            selected=mon["events"][-1]["joint"]
            check(history["computed_after_trial"] is True and history["physical"] is False
                  and history["repeat_only"] is True and history["accuracy_verified"] is False
                  and history["first_corroborated"]==accepted[0]
                  and history["confirmed_on"]==s["merge"][0]["confirmed_on"],
                  "wrong_render_context")
            for i,(v,k) in enumerate(zip(history["views"],STARTS,strict=True)):
                check((v["first"],v["last"],v["end_tick"])==(k,k+7,live[k+6]["tick"])
                      and v["name"]==selected["visits"][i] and
                      abs(v["movement_px"]-selected["projection"]["movement_px"][i])<1.e-7,
                      "wrong_render_source")
                for prefix in ("","measured_"):
                    left,right=v[prefix+"uv_left"],v[prefix+"uv_right"]
                    check(len(left)==len(right)==len(v[prefix+"corners_mm"])==8
                          and all(0<=x<1280 and 0<=y<720 for x,y in left+right)
                          and all(l[1]==r[1] for l,r in zip(left,right,strict=True)),
                          "clipped_render")
    if s["args"]["solver"]=="panel":
        check(s["solver"]=="panel" and len(s["decisions"])==3 and
              all(r["requested"]=="panel" and r["panel_ms"]>=0. and r["options"]
                  for r in s["decisions"]),"unobserved_panel")
    score=mon["events"][-1]["joint"]
    check(score["compatible"] is True and score["repeat_only"] is True and
          score["accuracy_verified"] is False,"evidence")
    windows={k:scan(d,start,stop,k) for k in (1,5,10)}
    check(all(n==s["full_window_min"][str(k)] for k,(n,_) in windows.items()),"windows")
    internal={k:scan(d,d[0],d[-1],k)[0] for k in (1,5,10)}
    check(all(n==s["window_count_min"][str(k)] for k,n in internal.items()),"internal_windows")
    fps=2500/(stop-start)
    check(math.isclose(s["fps"],fps),"wall_time")
    peak=max(range(1,len(d)),key=lambda k:d[k]-d[k-1])
    frame=live[peak]
    print(run,identifier)
    print("frames/sec",round(fps,6),"minimum and first interval",windows)
    print("max gap at",peak+1, "ms",round((d[peak]-d[peak-1])*1000,3),
          "accept",round((frame["accepted"]-frame["decoded"])*1000,3),
          "send",round(spans[peak]["send"]*1000,3))
    passed=all(min(n,internal[k])>=40*k for k,(n,_) in windows.items())
    if failed_timing_control:
        # A previous failure can be used as a content/decision control only.
        # It never counts as a successful wall-clock or throughput trial.
        check(s["gate"] is False and not passed and fps>=40 and
              {name for name,ok in s["checks"].items() if ok is not True}=={"limits"},
              "expected_failed_control")
        print("Control failed the time-window gate. Content comparison only.")
    else:
        check(s["gate"] is True and passed and fps>=40 and
              all(value is True for value in s["checks"].values()),"fps")
    return s,t


def compare(run,control,other_solver=False,*,failed_timing_control=False):
    s,t=inspect(run)
    r,u=inspect(control,failed_timing_control=failed_timing_control)
    check(s["inputs"]==r["inputs"] and s["binary"]==r["binary"] and
          (s["args"]["solver"]!=r["args"]["solver"])==other_solver,"different_experiment")
    check([x["crc"] for x in t["textures"]+t["still"]]==
          [x["crc"] for x in u["textures"]+u["still"]],"content")
    def decisions(report):
        m=report["monitor"]
        return ([x["dims"] for x in m["observations"]],m["events"][-1]["joint"])
    if other_solver:
        print("Different solvers, each with 3 corroborated poses. No solver equivalence claim.")
        print([(k["args"]["solver"],decisions(k)[1]["dims"]) for k in (s,r)])
    else:
        check(decisions(s)==decisions(r),"geometry_changed")
        print("Same solver, decisions and dimensions.")
    def total(result):
        return sum(x["after_replay_ms"] for x in result["turn_latency"])
    print("same 2524 inputs; post-replay time change (%)",
          round(100*(total(s)/total(r)-1),3))


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("--control")
    parser.add_argument("--other-solver",action="store_true",help="source comparison only")
    parser.add_argument("--failed-timing-control",action="store_true",
                        help="require a failed secondary receipt. The primary must still pass.")
    args=parser.parse_args()
    if args.control:
        compare(args.run,args.control,args.other_solver,failed_timing_control=args.failed_timing_control)
    else:
        check(not args.failed_timing_control and not args.other_solver,"missing_control")
        inspect(args.run)
