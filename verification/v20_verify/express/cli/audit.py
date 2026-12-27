"""No receiver, camera, browser or numerical libraries; audit saved host timings."""
from argparse import ArgumentParser
from bisect import bisect_left
from hashlib import sha256
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
EV=HERE.parent/"evidence"
ROOT=HERE.parents[3]
T=3024*750/94_400_000
HASH="d35748db0cb88222eacdf6214bcabde6e7c77abc7caea3dade00e09370cabe04"
FAULT="c2be0fc75f2ffed2ef28ee91b6e09fd6b57619d66902617c65578a33288630e8"


# The original Windows export was CRLF. This repository specifies LF for JSON.
FAULT_LF="768a8f751fdd818c9f501da48193cf6f3093b53ef593ae07fda8b5ec339be4b0"


def want(condition,why):
    if not condition:
        raise ValueError(why)


def windows(t,start=None,stop=None):
    out={}
    for h in (1,5,10):
        ends=t[bisect_left(t,t[0]+h):]
        if start is not None and stop-start>=h:
            ends=[start+h,*t[bisect_left(t,start+h):],stop]
        out[str(h)]=min((bisect_left(t,e)-bisect_left(t,e-h) for e in ends),default=None)
    return out


def inspect(path=EV):
    want(path.resolve()==path and (path==EV or path.parent==ROOT/".sim_out/v20/express"),"local_only")
    raw=(path/"summary.json").read_bytes()
    tr=(path/"trace.json").read_bytes()
    if path==EV:
        want(sha256(raw).hexdigest()==HASH,"pilot_digest")
        f=(EV/"differential.json").read_bytes()
        want(sha256(f).hexdigest() in (FAULT,FAULT_LF),"differential_digest")
        checks=json.loads(f)
        want([v["count"] for v in checks]==[0,0,0,8] and
             checks[-1]["packets"]["erasure"]==8,"failure_controls")
    r=json.loads(raw)
    want(sha256(tr).hexdigest()==r["trace_hash"],"trace_hash")
    t=json.loads(tr)
    want(r["physical"] is False and r["blind"] is False and r["unchanged"] is True,"scope")
    images,spans,hist=t["textures"],t["spans"],t["still"]
    n=len(images)
    groups=r["monitor"]["expected_starts"]
    count=1800*n+len(groups)*(15840+2)
    want(n==r["delivered"]==len(spans) and len(groups) in (1,3),"duration")
    want(r["source"]["count"]==r["native"]["packets"]==count and
         r["staged"]["ohx_datagrams"]==15840*len(groups),"packet_counts")
    want(r["join"]["matched"]==8*len(groups) and
         r["join"]["complete"]==len(groups) and r["transport_error"] is None,"join")
    delivery=[a["delivered"] for a in images]
    first=[v["first"] for v in spans]
    start,stop=r["source"]["start"],max(r["source"]["stop"],delivery[-1]+1e-8)
    want(stop-start+1e-6>=T*n and abs(T-r["source"]["period"])<1e-12,"clock")
    want(min(b-a for a,b in zip(first,first[1:]))>=T-1e-6,"source_compression")
    fps=n/(stop-start)
    want(abs(fps-r["fps"])<1e-7 and windows(delivery,start,stop)==r["full_window_min"]
         and windows(delivery)==r["window_count_min"],"frame_statistics")
    for i,v in enumerate(images,1):
        want(v["seq"]==i and v["tick"]==round(i*T*27_000_000) and
             first[i-1]<=v["complete"]<=v["decoded"]<=v["accepted"]<=v["delivered"],"live_order")
    want(not any(a["valid"] or a["selected"] for a in images[-10:]),"stale")
    want(len(hist)==len(t["ohx1_unlock"])==8*len(groups),"history_count")
    for k,j in enumerate(groups):
        record=r["express"][k]
        tag=j+7
        want(record["generation"]==k+1 and record["first"]==j and record["last"]==tag
             and record["join"]["matched"]==8 and record["join"]["complete"]==1,"sequence")
        for u in range(8):
            obs=hist[k*8+u]
            seq,a,b,c=t["ohx1_unlock"][k*8+u]
            want(seq==j+u==obs["seq"] and obs["crc"]==record["crc"][u] and
                 obs["first"]==a<=b<=record["seal_s"]<=record["decoded_s"]<=c and
                 obs["unlocked"]==c<=obs["accepted"],"unlock")
        via=r["monitor"]["confirmed"][str(tag)]
        want(next(x["seq"] for x in images if x["valid"] and x["end"]==tag)==via,"ack")
        replay=(record["wire_end_s"]-first[tag])*1000
        elapsed=(delivery[via-1]-first[j-1])*1000
        measured=r["latency"][k]
        want(abs(replay-measured["history_wire_ms"])<1e-6 and
             abs(elapsed-measured["trigger_to_ack_ms"])<1e-6,"latency")
        print(f"#{j}..{tag}, verified on #{via}, replay {replay:.3f} ms, "
              f"first exposure to corroboration {elapsed:.3f} ms")
    print("new LIVE frames",n,"datagrams",count,"CPU rate",round(fps,3),
          "minimum",windows(delivery,start,stop))
    if n<2500:
        want(r["gate"] is False,"short_cannot_pass_minute")
    print("Timing audit OK. Saved full gate",r["gate"])


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--run",type=Path,default=EV)
    inspect(p.parse_args().run)
