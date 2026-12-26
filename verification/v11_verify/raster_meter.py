"""Read-only status transactions plus C1/D1 monitoring for the live guard builds.

Reports *internal* raster and preview submission. This has no access to
the portable monitor and cannot establish lock, actual brightness or latency.
"""
from collections import Counter
from pathlib import Path
import argparse
import json
import secrets
import sys
import time
import hdmi_guard_port as link

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"software/host_pc"))
from geometry_v10.camera_status import crc_ok, decode as camera
from geometry_v10.region_status import decode as regions


class Bus:
    """Split complete packets before looking for op=0 replies inside the stream."""
    def __init__(self, on_commit=None, on_pair=None, camera_decoder=camera):
        self.camera_decoder=camera_decoder
        self.on_commit=on_commit
        self.on_pair=on_pair
        self.buf=bytearray()
        self.cnt=Counter()
        self.c1=[]
        self.d1=[]
        self.synced=False
        self.ticket=None
        self.reply=None

    def push(self, block):
        self.buf.extend(block)
        while len(self.buf)>1:
            k=self.buf[1]
            if self.buf[0]!=0xa5 or k not in (0x39,0x3b,0x4d,0x4e,0x5f):
                if self.synced:self.cnt["stray"]+=1
                del self.buf[0]
                continue
            size=20 if k==0x39 else 24
            if len(self.buf)<size:
                return
            raw=bytes(self.buf[:size])
            if size==24 and not crc_ok(raw):
                if self.synced:self.cnt["bad_crc"]+=1
                del self.buf[0]
                continue
            del self.buf[:size]
            self.synced |= size==24
            try:
                if k==0x5f:
                    if self.ticket is None or self.reply is not None:
                        raise ValueError("unexpected reply")
                    self.reply=link.decode(raw,0,self.ticket)
                    self.cnt["snapshots"]+=1
                elif k==0x4d:
                    r=self.camera_decoder(raw)
                    if r["kind"]=="commit":
                        self.c1.append(r["pair"])
                        if self.on_commit is not None:
                            self.on_commit(r)
                        if r["loc_errors"]:self.cnt["loc_error"]+=1
                    else:
                        self.cnt["waiting"]+=1
                elif k==0x4e:
                    r=regions(raw)
                    self.d1.append(r["pair"])
                    if not r["ok"] or r["epoch"]!=99:self.cnt["region_error"]+=1
                else:
                    self.cnt["unscored"]+=1
                    # A539 has no CRC. It can explain a gap, never qualify a
                    # frame or repair a missing C1/D1. Ignore A53B replies.
                    if k==0x39 and self.on_pair is not None:
                        self.on_pair(raw)
            except ValueError:
                self.cnt["bad_payload"]+=1

    def query(self, port, ticket):
        self.ticket=ticket
        self.reply=None
        t0=time.monotonic()
        request=link.encode(0,ticket)
        if port.write(request)!=len(request):
            raise RuntimeError("short status write")
        while time.monotonic()-t0<2.0:
            self.push(port.read(128))
            if self.reply is not None:
                t1=time.monotonic()
                self.ticket=None
                return dict(self.reply,begin=t0,end=t1)
        raise RuntimeError("no matching reply to status request")


def span(ids):
    steps=[(b-a)&0xffffffff for a,b in zip(ids,ids[1:])]
    return dict(count=len(ids),first=ids[0] if ids else None,last=ids[-1] if ids else None,
                jumps=sum(d!=1 for d in steps),duplicates=len(ids)-len(set(ids)))


def summarize(rows, bus, kind):
    if len(rows)<2 or kind not in (30,42):
        raise ValueError("need at least two hardware snapshots")
    first,last=rows[0],rows[-1]
    target=(56_000_000 if kind==30 else 78_400_000)/(3792*492)
    errors=Counter({k:v for k,v in bus.cnt.items()
                    if k not in ("unscored","snapshots") and v})
    if bus.cnt["snapshots"]!=len(rows) or len({r["nonce"] for r in rows})!=len(rows):
        errors["result_count"]+=1
    delta=Counter()
    for r in rows:
        if (not all(r[k] for k in ("configured","live","scan_recent","g25_high")) or
                any(r[k] for k in ("busy","failed","i2c_error","scan_errors_sat8")) or
                r["echo"]!=90 or r["step"]!=51):
            errors["internal_health"]+=1
        if (r["op"]!=0 or r["desired"]!=r["applied"] or r["phase"]!=r["last_scan_phase"]
            or (r["controls"],r["applied"])!=(first["controls"],first["applied"])):
            errors["profile"]+=1
        if not 0<=r["end"]-r["begin"]<=0.5:
            errors["timing_uncertainty"]+=1
    for a,b in zip(rows,rows[1:]):
        tmin=b["begin"]-a["end"]
        tmax=b["end"]-a["begin"]
        if not 0<tmin<=tmax<4:
            errors["counter_scope"]+=1
        steps={k:(b[k]-a[k])%(256 if k=="skipped8" else 65536)
               for k in ("scans16","both_lit16","published16","skipped8","polls16")}
        delta.update(steps)
        n=steps["scans16"]
        if not max(1,60*tmin-1.5)<=n<=60*tmax+1.5:
            errors["scan_clock"]+=1
        if not 0<steps["polls16"]<=tmax*7+1:errors["polling"]+=1
        if steps["both_lit16"]!=n:errors["dark_scan"]+=1
        if steps["skipped8"]:errors["skipped"]+=1
        if abs(steps["published16"]-n*target/60.)>2.5:errors["publication_gap"]+=1
    scans,frames=delta["scans16"],delta["published16"]
    if not scans:
        raise ValueError("no raster activity")
    seconds=scans/60.
    submitted=frames/seconds
    if seconds<8 or abs(submitted-target)>max(.12,2/seconds):
        errors["duration_or_rate"]+=1
    c1,d1=span(bus.c1),span(bus.d1)
    ids=set(bus.c1)&set(bus.d1)
    if c1["jumps"] or d1["jumps"] or c1["duplicates"] or d1["duplicates"]:
        errors["sequence"]+=1
    if abs(frames-len(ids))>3 or len(set(bus.c1)^set(bus.d1))>2 or not ids:
        errors["commit_coverage"]+=1
    elapsed=(last["begin"]+last["end"]-first["begin"]-first["end"])/2
    if elapsed<=0:raise ValueError("host time")
    return dict(samples=len(rows),profile=kind,expected_hz=round(target,5),
         raster_seconds=round(seconds,4),host_elapsed_s=round(elapsed,4),
         raster_hz_host=round(scans/elapsed,4),preview_hz_per_60hz_raster=round(submitted,5),
         preview_hz_host=round(frames/elapsed,4),deltas=dict(delta),c1=c1,d1=d1,
         common_commit_ids=len(ids),both_sides_nonzero=delta["both_lit16"]==scans,
         raw_0502_values=sorted(set(r["reg0502"] for r in rows)),
         phase=last["phase"],rgb=last["rgb"],quiet=last["quiet"],
         transport_counts=dict(bus.cnt),errors=dict(errors),internal_ok=not errors,
         screen_verified=False,network_verified=False,measured_dimensions=False)


def run(wired, seconds):
    from live_binding import RESULTS, decode, stamp, store
    from hdmi_uart_win import open_port
    if not 10<=seconds<=1200:raise ValueError("duration must be 10..1200 seconds")
    if wired.startswith("trial19_"):
        sys.path.insert(0, str(ROOT/"verification/v19_verify"))
        from qualification import decode
    info,_,_=decode(wired)
    name=info["run"]
    if not name.startswith(("guard30_","guard42_","osr1_","osr2_")):
        raise ValueError("paired guard build required")
    target=30 if name.startswith("guard30_") else 42
    out=RESULTS/("raster_"+stamp())
    out.mkdir(exist_ok=False)
    rows=[]
    bus=Bus()
    ticket=secrets.randbelow(65536)
    print(out.name,flush=True)
    try:
        with open_port(921600) as port:
            start=time.monotonic()
            while True:
                rows.append(bus.query(port,(ticket+len(rows))&65535))
                if rows[-1]["begin"]-start>=seconds:
                    break
                next_t=rows[-1]["begin"]+1
                while time.monotonic()<next_t:
                    bus.push(port.read(128))
        summary=summarize(rows,bus,target)
    finally:
        stamp_hash=store(out/"counters.json",
            dict(run=name,board=wired,snapshots=rows,counts=dict(bus.cnt),c1=bus.c1,d1=bus.d1))
    summary.update(run=name,board=wired,evidence=stamp_hash)
    store(out/"summary.json",summary)
    print(json.dumps(summary),flush=True)
    return summary["internal_ok"]


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("wired")
    p.add_argument("--seconds",type=int,default=30)
    p.add_argument("--query-com9",action="store_true",
                   help="Send status queries only, without changing display controls.")
    args=p.parse_args()
    if not args.query_com9:p.error("status is request/reply, specify --query-com9")
    raise SystemExit(0 if run(args.wired,args.seconds) else 1)
