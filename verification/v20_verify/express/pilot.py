"""Short localhost test. No front end; this stops at CPU BGRX."""
from argparse import ArgumentParser
from datetime import datetime
from multiprocessing import freeze_support
from pathlib import Path
import sys
from time import perf_counter as clock

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/"cadence"),str(HERE.parent)]
from express import driver
from express.driver import b
from express.source import OUT


def main():
    p=ArgumentParser()
    p.add_argument("--frames",type=int,default=230)
    p.add_argument("--visits",type=int,choices=[1,3],default=1)
    p.add_argument("--spin",action="store_true")
    args=p.parse_args()
    b.cv2.setNumThreads(1)
    room=b.memory()
    before=driver.sources()
    started=clock()
    binary=driver.build()
    source_at=clock()
    src=driver.ExpressSource(binary,"center_near","moving_a","center_near",args.frames,0,args.visits)
    loaded=clock()
    folder=OUT/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder.mkdir()
    print(folder,flush=True)
    result,trace,last=driver.process(src,passive=not args.spin)
    b.summarize(src,result,trace)
    checks=driver.audit(src,result,trace)
    result["cold_ms"].update(sender=(source_at-started)*1000,templates=(loaded-source_at)*1000)
    result.update(trace_hash=b.emit(folder/"trace.json",trace),code=before,
                  unchanged=before==driver.sources(),sender=b.digest(binary),args=vars(args),
                  scope="synthetic_OHX1_localhost_IOCP_lookahead_CPU_BGRX",memory_kib=room,
                  physical=False,eyes=False,blind=False,short=args.frames<2500)
    result["gate"] &= result["unchanged"] and not result["short"]
    print("SHA256",b.emit(folder/"summary.json",result))
    print("checks",checks,"regular",result["checks"])
    print("decisions",result["decisions"])
    print("summary",result["transport_error"],result["fps"],result["full_window_min"])
    print("latency",result["latency"])
    print("RELEASE",result["gate"])


if __name__=="__main__":
    freeze_support()
    main()
