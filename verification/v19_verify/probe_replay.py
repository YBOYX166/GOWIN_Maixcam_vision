"""Paired, no-photo experiment for the open-preview surface checker.

One 8-frame anchor, then 16 later exposures withheld from all selectors.
Every policy sees identical captures and submits to the same production pose,
motion and native-Q6 tests. This replay cannot qualify a rate or dimensions.
"""
import argparse
from collections import Counter
import time
from pathlib import Path

from dev_roll import np, require, save, version
from selection import current_trial, data
from prove_live import session, cloud_input
from light_repeat import Tap
from geometry_v11 import measure, burst
from geometry_v11.quality import scoped_motion, solid_evidence
from geometry_v11.v19 import acquire, flank, probe_strata
from geometry_v11.joint import current
from geometry_v11.optics import native
from geometry_v11.studio import cadence

METHODS = ("baseline", "middle", "halves", "repeat", "bend", "quota", "blocks", "axis")
SIZE = 24


class Window(Tap):
    def __call__(self, f):
        with self.lock:
            if not self.armed:
                return
            f = dict(f, rx_epoch=self.view.epoch)
            if self.window:
                prior = self.window[-1]
                if ((f["frame_id"]-prior["frame_id"])&0xffffffff != 1 or
                        f["generation"] != prior["generation"] or f["rx_epoch"] != prior["rx_epoch"]):
                    self.window.clear()
                    self.breaks += 1
            self.window.append(f)
            if len(self.window)==SIZE:
                self.armed=False
                self.ready.set()

    def take(self):
        with self.lock:
            require(self.ready.is_set() and len(self.window)==SIZE, "window not ready")
            rows, self.window = self.window, []
            return rows


def open_anchor(raw, cam, rays):
    score = burst.check([(f["raw_left"].copy(), f["raw_right"].copy()) for f in raw])
    zones = scoped_motion.inspect(raw, rays) if score>1. else None
    ev = native.Evidence(raw) if zones is None else zones.evidence(raw)
    chart, box, original = flank.solve(ev, cam, raw, zones=zones)
    return zones, ev, chart, box, original


def evaluate(name, anchor, raw, future, cam, rays):
    zones, ev, chart, box, original = anchor
    stat = Counter()
    contact = []
    def pick(x,y,take):
        contact.append(len(take))
        return probe_strata.choose(x,y,take,ev,policy=name)
    eyes = flank.lightcurve(ev.eyes)
    guard = flank.PreviewGuard(raw[-1],rays,box,zones) if zones is not None else None
    try:
        if name=="baseline":
            engine=original
        else:
            engine=current.Refit(chart,eyes,*ev.observed,box,sampler=pick)
            acquire.half_check({}, ev, engine)
            solid_evidence.check(box,cam,eyes,ev.observed,refit=engine)
        probe=flank.Probe(engine,eyes,ev.observed[1],guard,cam)
    except measure.NUMERIC as e:
        return dict(reject=str(e)[:72],candidates=contact,decisions={},passed=0)
    last=None
    signals=[]
    for frame in future:
        try:
            facet=probe.challenge(measure.planes(frame),frame)
            require(facet["frame"]==measure.identity(frame) and "dims" not in facet, "binding")
        except measure.NUMERIC as e:
            last=None
            stat[str(e)[:72]]+=1
            signals.append(False)
            continue
        uv=np.asarray((facet["left"],facet["right"]))
        visible = bool(last is not None and np.linalg.norm(uv-last,axis=2).max()<=1.5)
        stat["paired" if visible else "confirming"]+=1
        signals.append(visible)
        last=uv
    return dict(candidates=contact, decisions=dict(stat), passed=sum(signals), hits=signals)


def experiment(rows, geom, cam, rays):
    # Verify the consecutive stimuli, including the two inter-group steps.
    for a,b in zip(rows,rows[1:]):
        require((b["frame_id"]-a["frame_id"])&0xffffffff==1
                and b["rx_epoch"]==a["rx_epoch"] and b["generation"]==a["generation"]
                and cadence.interval((b["certificate"]["tick"]-a["certificate"]["tick"]) &
                                     0xffffffffffffffff, 1,42), "nonconsecutive")
    groups=[acquire.verified(geom,rows[i:i+8]) for i in range(0,len(rows),8)]
    eyes=[key for _,keys in groups for key in keys]
    require(len(eyes)==SIZE and all(len(set(s))==SIZE for s in zip(*eyes))
            and len({f["crc32"] for f in rows})==SIZE, "duplicate")
    raw=groups[0][0]
    try:
        prepared=open_anchor(raw,cam,rays)
    except measure.NUMERIC as e:
        return dict(refused=str(e)[:72])
    return {name:evaluate(name,prepared,raw,rows[8:],cam,rays) for name in METHODS}


def summarize(records):
    summary={}
    for name in METHODS:
        ok=[r[name] for r in records if name in r]
        fields=Counter()
        for item in ok:
            fields.update(item["decisions"])
        summary[name]=dict(anchors=len(ok), refusals=dict(Counter(r["reject"] for r in ok if "reject" in r)),
                           decisions=dict(fields), visible=sum(r["passed"] for r in ok),
                           eligible_later=(SIZE-8)*len(records))
    return summary


def main(proof, count):
    require(1<=count<=64 and native.connect(),"requirements")
    current_trial(data(proof))
    binding,geom,grid=session(proof)
    require(cadence.speed(geom)==42 and geom.wire.epoch==99, "not a live candidate")
    stamp=version(Path(__file__))
    tap=Window()
    cam,rays=measure.camera(geom),scoped_motion.Rays(grid)
    results=[]
    used=set()
    reader=cloud_input
    if binding["transport"]=="OSR3":
        from geometry_v11.v19 import osr3_live as reader
    with reader.live(geom,grid,reader="iocp",transport=binding["transport"],on_frame=tap) as rx:
        tap.view=rx
        for _ in range(count):
            tap.arm()
            deadline=time.perf_counter()+12.
            while not tap.ready.wait(.04) and not rx.closed and time.perf_counter()<deadline:
                rx.drain()
            rows=tap.take()
            require(all(f["frame_id"] not in used for f in rows), "overlapping captures")
            used.update(f["frame_id"] for f in rows)
            res=experiment(rows,geom,cam,rays)
            results.append(dict(first=rows[0]["frame_id"],last=rows[-1]["frame_id"],**res))
            del rows
            rx.drain()
    current_trial(data(proof))
    require(stamp==version(Path(__file__)) and len(used)==SIZE*count, "mixed sources")
    summary=summarize(results)
    print("anchor refusals",dict(Counter(r["refused"] for r in results if "refused" in r)))
    for name,values in summary.items():
        print(name,values)
    save("probe_strata",dict(proof=proof,receiver=binding["receive_proof"],sources=stamp,
           qualifies_rate=False, metric_accuracy=False,numeric_only=True, methods=list(METHODS),
           size=SIZE,events=results,resets=tap.breaks,summary=summary))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("proof")
    p.add_argument("--count",type=int,default=12)
    main(**vars(p.parse_args()))
