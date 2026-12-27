"""Optional owner-run OHX1 browser check. No hardware or desktop browser."""
from argparse import ArgumentParser
from datetime import datetime
import json
from multiprocessing import freeze_support
from pathlib import Path
import sys
from time import perf_counter as clock

HERE=Path(__file__).resolve().parent
VERIFY=HERE.parents[1]
sys.path[:0]=[str(VERIFY/"cadence"),str(VERIFY/"viewer"),str(VERIFY)]
from express import driver
from express.driver import b
from express.source import OUT
import terminal


def sources(extra=()):
    files=driver.sources()
    for path in (Path(__file__),*extra):
        files[path.resolve().relative_to(b.ROOT).as_posix()]=b.digest(path)
    return files


def main(absolute=None,extra=()):
    # A custom owner entry may call main(factory, (owner_file,...)).
    # factory(src) only swaps the local pacer and returns the new DLL path.
    p=ArgumentParser()
    p.add_argument("--pilot",action="store_true",help="425 diagnostic frames, one visit")
    p.add_argument("--spin",action="store_true")
    p.add_argument("--absolute",action="store_true",help="owner-bound absolute deadline pacer")
    args=p.parse_args()
    if args.absolute and (not callable(absolute) or not extra):
        p.error("--absolute requires a bound owner factory and its source files")
    b.cv2.setNumThreads(1)
    room=b.memory()
    before=sources(extra)
    t0=clock()
    binary=driver.build()
    t1=clock()
    src=driver.ExpressSource(binary,"center_near","moving_a","center_near",
                             425 if args.pilot else 2500,0,1 if args.pilot else 3)
    if args.absolute:
        binary=Path(absolute(src))
    sender=b.digest(binary)
    t2=clock()
    folder=OUT/("browser_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    folder.mkdir()
    print(folder,room,flush=True)
    with terminal.Latest(synthetic=True,audit=True) as screen, terminal.browser(screen) as read:
        ready=clock()
        result,trace,last=driver.process(src,screen,"panel",not args.spin,True)
        sample=json.loads(read("sample"))
    terminal.inspect(src,result,trace,last,screen,sample)
    driver.audit(src,result,trace)
    result["cold_ms"].update(sender=(t1-t0)*1000,templates=(t2-t1)*1000,browser=(ready-t2)*1000)
    result.update(trace_hash=b.emit(folder/"trace.json",trace),code=before,
                  unchanged=sources(extra)==before and b.digest(binary)==sender,
                  sender=sender,args=vars(args),physical=False,eyes=False,blind=False,short=args.pilot,
                  scope="synthetic_OHX1_localhost_IOCP_lookahead_rAF_putImageData_ACK")
    result["gate"] &= result["unchanged"] and not args.pilot
    print("SHA256",b.emit(folder/"summary.json",result))
    print("live",result["fps"],result["full_window_min"])
    print("browser",{k:v for k,v in result["display"].items() if k not in
                     ("last_hash","reference_hash","missing")})
    print("latency",result["latency"])
    print("gate",result["gate"],result["checks"],result["ohx1_checks"])


if __name__=="__main__":
    freeze_support()
    main()
