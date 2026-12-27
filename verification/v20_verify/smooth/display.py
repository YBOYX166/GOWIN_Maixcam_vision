"""Caller-selected 425 or 2500 actual browser draws. Synthetic exposures only.

Same pacing DLL, source, OHX1 restoration, panel solver, checks and real
WebSocket acknowledgements as express/cli/browser.py. No device, headless
local Edge only. The optional renderer does not participate in measurement.
"""
from argparse import ArgumentParser
from datetime import datetime
from multiprocessing import freeze_support
from pathlib import Path
from time import perf_counter as clock
import json
import sys

HERE=Path(__file__).resolve().parent
VERIFY=HERE.parent
sys.path[:0]=[str(VERIFY/"cadence"),str(VERIFY/"viewer"),str(VERIFY)]
from express import driver
from express.driver import b
from geometry_v11.v20.smooth import SmoothLatest
import terminal
from trace_check import diagnose


def sources():
    paths=driver.sources()
    for root in (HERE,b.BASE/"smooth",VERIFY/"express"/"cli"):
        for f in root.iterdir():
            if f.is_file() and f.suffix in (".py",".js",".html",".cjs"):
                paths[f.relative_to(b.ROOT).as_posix()]=b.digest(f)
    return paths


def main():
    p=ArgumentParser()
    time=p.add_mutually_exclusive_group(required=True)
    time.add_argument("--pilot",action="store_true",help="One group, never a minute gate")
    time.add_argument("--minute",action="store_true",help="Three groups, 2500 frames")
    args=p.parse_args()
    b.cv2.setNumThreads(1)
    room=b.memory()
    before=sources()
    t0=clock()
    binary=driver.build()
    t1=clock()
    src=driver.ExpressSource(binary,"center_near","moving_a","center_near",
                             425 if args.pilot else 2500,0,1 if args.pilot else 3)
    sender=b.digest(binary)
    t2=clock()
    parent=b.ROOT/".sim_out"/"v20"/"smooth"
    b.require(parent.resolve()==parent,"redirected_output")
    folder=parent/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True,exist_ok=False)
    print(folder,room,flush=True)
    with SmoothLatest(synthetic=True,audit=True) as screen, terminal.browser(screen) as read:
        ready=clock()
        result,trace,last=driver.process(src,screen,"panel",True,True)
        sample=json.loads(read("sample"))
    terminal.inspect(src,result,trace,last,screen,sample)
    driver.audit(src,result,trace)
    extra=diagnose(result,trace)
    result["cold_ms"].update(sender=(t1-t0)*1000,templates=(t2-t1)*1000,browser=(ready-t2)*1000)
    result.update(trace_hash=b.emit(folder/"trace.json",trace),code=before,
                  unchanged=sources()==before and b.digest(binary)==sender,
                  sender=sender,args=vars(args),physical=False,eyes=False,blind=False,short=args.pilot,
                  scope="synthetic_OHX1_localhost_IOCP_lookahead_smooth_rAF_putImageData_ACK",
                  sample=sample,detail=extra)
    # These add checks. Every original check remains in force, including
    # every boundary window, receipt sequence and 120 ms freshness.
    empty=extra["first_empty"]
    result["smooth_checks"]=dict(
        same_frame=extra["match_handoff"] and extra["ACKs"]==src.periods,
        confirmed_draws=len(extra["observed"])==len(src.starts),
        empty=bool(empty and not empty["selected"] and not empty["valid"] and
                   empty["receive_to_ack_ms"]<120 and
                   ("未确认当前箱体" in sample[-1] or "没有新帧" in sample[-1])),
        synthetic_templates=extra["different_templates"]==1+16*len(src.starts))
    result["gate"] &= result["unchanged"] and not args.pilot and all(result["smooth_checks"].values())
    print("SHA256",b.emit(folder/"summary.json",result))
    print("live",result["fps"],result["full_window_min"])
    print("browser",{k:v for k,v in result["display"].items() if k not in
                     ("last_hash","reference_hash","missing")})
    print("turns",extra["observed"],extra["first_joint"],extra["first_empty"])
    print("gate",result["gate"],result["checks"],result["ohx1_checks"],result["smooth_checks"])
    if args.minute:
        b.require(result["gate"],"minute performance")


if __name__=="__main__":
    freeze_support()
    main()
