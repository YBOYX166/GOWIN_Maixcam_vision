"""HD host integration, one minute of real wall-clock loopback.

Optical images are synthetic. Their Q6 bytes were produced by two
independent Verilator capture runs. All stills and the corroborating LIVE
patterns have separate source hashes. Payloads are cycled to load the
receiver; do not count a repeated texture as a new physical exposure.
No camera, adapter change, simulated screen or firmware download.
"""
from argparse import ArgumentParser
from datetime import datetime
from multiprocessing import freeze_support
from pathlib import Path
import sys

from fixture import ROOT, w, packets, pack
import loopback as loop

sys.path.insert(0,str(Path(__file__).parent/"optical_core"))
import follow
from follow import compare, require, write, digest

# 3 x 8 measured slots, 3 x 8 subsequent patterns, then one empty texture.
# A three-view session starts on LIVE #1. No replay includes that exposure.


def source(conn, port, periods, origin, later, control, first):
    require(first in (0,3,6),"only_same_native_camera")
    n = (periods-24)//3
    groups = []
    camera = None
    for j in range(3):
        k = first+j
        batch, initial, _ = compare.read(origin,k)
        checks, probe = follow.read(later,k,origin)
        if camera is None:
            camera = initial["cam"]
        require(initial["cam"]==probe["cam"]==camera and initial["q6"]!=probe["q6"]
                and initial["inputs"]!=probe["inputs"],"changed_camera_or_repeated_input")
        live, replay, other = [],bytearray(),[]
        start = 10+n*j
        for i,(img,nxt) in enumerate(zip(batch,checks,strict=True)):
            live.append(loop.Template(pack(img,False)))
            other.append(loop.Template(pack(nxt,False)))
            replay.extend(b"".join(packets(pack(img,True),seq=start+i+1)))
        require(len(set(t.sums[-1].item() for t in live+other))==16,"reused_live_pattern")
        groups.append((start,live,replay,other))
        del batch, checks
    empty, info, _ = compare.read(control,12)
    require(info["cam"]==camera,"empty_camera_mismatch")
    removed=loop.Template(pack(empty[0],False))
    del empty
    loop.sender(conn,port,periods,camera,groups,removed)


class Monitor:
    def __init__(self,periods):
        self.periods = periods
        self.records = {}
        self.states = []
        self.first_ack = {}
        self.held = self.guide_error = 0
        self.starts = [11+(periods-24)//3*i for i in range(3)]
        self.last = None

    def __call__(self, station, frame, mark, delivered):
        if self.last is None:
            try:
                station.begin_turns(frame,confirmed=True,now=delivered)
            except ValueError:
                self.guide_error += 1
        self.last = frame.seq
        state = station.turn_state
        if state and (not self.states or state!=self.states[-1]):
            self.states.append(state)
        result=station.result
        if result and result.last not in self.records:
            self.records[result.last]=dict(start=result.first, end=result.last, via=frame.seq,
                                           group_ms=round(result.processing_ms,3),
                                           solver=result.audit.get("solver"),
                                           reason=result.audit["reason"],
                                           dims=None if not result.box else result.box["dims"])
        if mark["compatible"]:
            end = mark["measurement_end"]
            self.first_ack.setdefault(end,frame.seq)
            if (frame.seq>self.periods-10 or
                    any(end<k<=frame.seq for k in self.starts)):
                self.held += 1
        require(not mark["new_measurement"],"live_as_measurement")

    def report(self):
        ok = (len(self.records)==3 and len(self.first_ack)==3 and self.states
              and self.states[-1].get("phase")=="complete" and not self.held
              and (self.states[-1]["summary"]["show_model"] or
                   self.states[-1].get("joint",{}).get("compatible",False)))
        return dict(guide_error=self.guide_error, observations=list(self.records.values()),
                    expected_starts=self.starts, confirmed=self.first_ack, events=self.states,
                    stale_confirmations=self.held, completed=bool(ok))


def trial(args):
    n = args.frames
    require(1250<=n<=2500,"use_30_to_60_seconds")
    files=[Path(__file__),Path(loop.__file__),Path(follow.__file__)]
    modules=ROOT/"software/host_pc/geometry_v11/v20"
    files += list(modules.glob("*.py")) + [modules/"wire_native.cpp"]
    before={p.relative_to(ROOT).as_posix():digest(p) for p in files}
    result = loop.run(n,transmitter=source,monitor=Monitor(n),solver=args.solver,
                      config=(args.initial,args.later,args.empty,args.first))
    require(all(digest(p)==before[p.relative_to(ROOT).as_posix()] for p in files),"code_changed")
    result.update(source_code=before, live_templates=49, simulated_q6=True,
                  synthetic_inputs=True, still_views=3, physical=False,
                  initial=args.initial, later=args.later, first=args.first, empty=args.empty)
    folder=ROOT/".sim_out/v20"
    name="link_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f")+".json"
    print(name,write(folder/name,result))
    print({k:result[k] for k in ("measured_wall_fps","consecutive","frame_gap_ms",
                                 "window_count_min","missing","live","still","station")})
    m=result["monitor"]
    print("TURN",m["completed"],m["stale_confirmations"],m["observations"])


if __name__=="__main__":
    freeze_support()
    p=ArgumentParser()
    p.add_argument("initial")
    p.add_argument("later")
    p.add_argument("--empty",default="center_near")
    p.add_argument("--solver",choices=("original","contour","joint","surface","panel"),default="joint")
    p.add_argument("--frames",type=int,default=2500)
    p.add_argument("--first",type=int,choices=(0,3,6),default=0)
    trial(p.parse_args())
