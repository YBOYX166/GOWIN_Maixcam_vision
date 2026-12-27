"""Read-only benchmark verifier, including failed windows.

Use --preserve only for the pinned full-length synthetic runs. Raw byte
archives are created once; no input or prior record is ever rewritten.
"""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json
import re
import numpy as np
from trace_check import load, diagnose, stats

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
EVIDENCE=HERE/"evidence"
REFERENCE=EVIDENCE/"reference"
PIN="2f92dd97b5a04f868d490f011102b5c00d851769f3a661ba94feee2bd33034f4"


def require(condition,reason):
    if not condition:
        raise ValueError(reason)


def windows(times,start=None,stop=None):
    # Independent implementation of [t-w,t), including both boundaries.
    out={}
    for w in (1,5,10):
        lo,hi=(times[0],times[-1]) if start is None else (start,stop)
        ends=[a for a in times if a>=lo+w]
        if start is not None and hi-lo>=w:
            ends.extend([lo+w,hi])
        if not ends:
            out[str(w)]=None
            continue
        x=np.searchsorted(times,ends,side="left")
        y=np.searchsorted(times,np.asarray(ends)-w,side="left")
        out[str(w)]=int((x-y).min())
    return out


def check(folder):
    r,t=load(folder)
    digest=sha256((folder/"summary.json").read_bytes()).hexdigest()
    if folder==REFERENCE:
        require(digest==PIN,"reference_summary_changed")
    require(all(r.get(k) is False for k in ("physical","eyes","blind")),"not_lab")
    require(r["source_templates"]==(17 if r["short"] else 49),"template_count")
    items=[e for e in t["browser"] if e["status"]=="draw"]
    view=r["display"]
    require(len(items)>1,"empty")
    complete=np.array([e["complete"] for e in items])
    ack=np.array([e["ack"] for e in items])
    js=np.array([e["browser_done"]*.001 for e in items])
    first=np.array([t["spans"][e["seq"]-1]["first"] for e in items])
    window=r["source"]["start"],max(r["source"]["stop"],ack[-1]+1e-8)
    verify={
        "js_1_5_10":windows(js),"ack_1_5_10":windows(ack,*window),
        "js_gap_ms":stats(np.diff(js)*1000),"ack_gap_ms":stats(np.diff(ack)*1000),
        "receive_to_ack_ms":stats((ack-complete)*1000),
        "transmit_to_ack_ms":stats((ack-first)*1000)}
    for key,val in verify.items():
        require(val==view[key],"mismatch "+key)
    passed=all((v[str(w)] or 0)>=40*w for w in (1,5,10)
               for v in (verify["js_1_5_10"],verify["ack_1_5_10"]))
    require(passed==view["checks"]["min_40"],"window_status")
    require(bool(np.all(ack-complete<.120))==view["checks"]["freshness"],"lifetime")
    extra=diagnose(r,t)
    if "detail" in r:
        require(r["detail"]==extra,"detail_changed")
    expected=not r["short"] and r["unchanged"] and all(all(c.values()) for c in
             (r["checks"],r["ohx1_checks"],view["checks"],r.get("smooth_checks",{})))
    require(bool(expected)==r["gate"],"gate_mismatch")
    return dict(summary_sha256=digest,trace_sha256=r["trace_hash"],run_pass=r["gate"],
                draws=len(items),fps=view["fps"],**verify,
                before_seq=extra["stages"]["ack"]["violations_before"],
                observations=extra["observed"],empty=extra["first_empty"])


def preserve(folder,report):
    where=ROOT/".sim_out"/"v20"
    baseline=folder==where/"express"/"browser_20261227_222932_500932"
    candidate=folder.parent==where/"smooth" and re.fullmatch(r"\d{8}_\d{6}_\d{6}",folder.name)
    require(baseline or candidate,"unexpected_source")
    r,t=load(folder)
    require((baseline and report["summary_sha256"]==PIN) or
            (candidate and not r["short"] and len(t["spans"])==2500 and r["scope"]==
              "synthetic_OHX1_localhost_IOCP_lookahead_smooth_rAF_putImageData_ACK" and
              r["inputs"]==load(REFERENCE)[0]["inputs"]),"unbound_source")
    dest=REFERENCE if baseline else EVIDENCE/folder.name
    require(dest.resolve()==dest and not dest.exists(),"existing_or_redirected_archive")
    blobs={}
    for key in ("summary","trace"):
        p=folder/(key+".json")
        require(p.resolve()==p,"unexpected_redirect")
        data=p.read_bytes()
        require(sha256(data).hexdigest()==report[key+"_sha256"],"changed_source")
        blobs[p.name]=data
    dest.mkdir(parents=True,exist_ok=False)
    for name,data in blobs.items():
        with (dest/name).open("xb") as f:
            f.write(data)
    require(check(dest)==report,"archive_mismatch")
    print("verified",dest)


def main():
    p=ArgumentParser()
    p.add_argument("folder",type=Path,nargs="?",default=REFERENCE)
    p.add_argument("--preserve",action="store_true",help="one-time immutable lab copy")
    args=p.parse_args()
    folder=args.folder.resolve()
    report=check(folder)
    print(json.dumps(report,ensure_ascii=False,allow_nan=False,indent=2))
    if args.preserve:
        preserve(folder,report)


if __name__=="__main__":
    main()
