"""Drop selected complete captures ONLY between the verified receiver and analysis.

The wire, COM9 and sensor firmware are untouched. No browser, renderer, or
chip throughput can be certified by this deliberate impairment experiment.
The only saved data are timing, IDs, counts, reason codes and source digests.
"""
import argparse
from collections import Counter
from pathlib import Path
from threading import Event
import time

from dev_roll import require, save, np
from dev_pixels import sha

MASK = (1 << 32)-1
SIZES = (1, 2, 3, 5)


class Masked:
    """Keep receiver timing, clock, generation, discontinuities and oldest eviction."""
    def __init__(self, rx, hidden):
        self.rx, self.hidden = rx, hidden

    @property
    def frame_ready(self):
        return getattr(self.rx,'frame_ready',None)

    @property
    def closed(self):
        return self.rx.closed

    def read(self, when):
        gen, ring, rate, counts = self.rx.read(when)
        return gen, tuple(f for f in ring if f["frame_id"] not in self.hidden), rate, counts

    def drain(self):
        # Receive-side stats must continue to include the deliberately masked
        # exposures. Only analysis is under test.
        return self.rx.drain()


def marker(solid, frame):
    from geometry_v11 import measure
    state = solid["state"]
    if state == "facets":
        face = solid["facet"]
        require(face["frame"] == measure.identity(frame) and not face["accuracy_verified"]
                and not any(k in solid for k in ("box","pose"))
                and not any(k in face for k in ("dims","volume","volume_l","rig_range_mm")),
                "invalid face release")
    elif state == "live":
        require(solid["frame"] == frame["frame_id"] and solid["crc"] == frame["crc32"]
                and solid["support"] >= 2 and solid["box"]["fresh"]
                and not solid["box"]["accuracy_verified"], "invalid box release")
    else:
        require("box" not in solid and "facet" not in solid, "stale release")
    return state


class Campaign:
    def __init__(self, repeats, sizes=SIZES, spacing=8):
        require(1 <= repeats <= 10 and sizes and all(k in SIZES for k in sizes), "loss plan")
        require(type(spacing) is int and 8 <= spacing <= 126, "spacing")
        self.spacing = spacing
        self.plan = tuple(sizes)*repeats
        self.hidden = set()
        self.received = {}
        self.events = []
        self.active = None
        self.finished = Event()
        self.last = self.tier = None
        self.count = 0
        self.stats = Counter()

    def receipt(self, frame):
        # The receive callback and analysis observer run on separate threads.
        # No access to the mutable dictionary from analysis until both join.
        i = int(frame["frame_id"])
        require(i not in self.received, "duplicate exposure")
        self.received[i] = (float(frame["seconds"]), int(frame["certificate"]["tick"]))

    def observe(self, gen, ring, meta):
        f = ring[-1]
        require(meta["live"] and meta["origin"] == "hardware"
                and meta["rx_generation"] == gen, "bad receiver")
        state = marker(meta["solid"], f)
        self.record(gen, int(f["frame_id"]), f["seconds"], time.perf_counter(), state)

    def record(self, gen, i, received, decision, state):
        require(i not in self.hidden, "intended loss reached solver")
        self.stats[state] += 1
        stable = state in ("live", "facets")
        if self.active is not None and self.active["generation"] != gen:
            # A real decoder/relay restart invalidates the controlled loss.
            # Charge the attempt to the denominator, never carry a vote or
            # silently retry until it succeeds.
            require(not stable, "published on first frame of new generation")
            self.active.update(interrupted=i)
            self.active = None
            self.count = 0
            if len(self.events) == len(self.plan):
                self.finished.set()
        if self.active is not None:
            row = self.active
            require(row["size"]+1 <= (i-row["before"]) & MASK < (1<<31), "invalid restart")
            if not row["samples"]:
                row.update(first=i, first_rx=received, first_state=state)
                require(not stable, "one-vote or stale release")
            row["samples"] += 1
            row["states"][state] += 1
            if state == row["kind"]:
                require(row["samples"] >= 2, "no confirmation interval")
                row.update(done=i, decision=decision)
            if "done" in row or decision-row["first_rx"] >= 3.:
                self.active = None
                self.count = 0
                if len(self.events) == len(self.plan):
                    self.finished.set()
        consecutive = self.last is not None and (i-self.last) & MASK == 1
        if not stable or self.active or self.finished.is_set():
            self.count = 0
        elif not consecutive or self.tier != (gen,state):
            self.count = 1
        else:
            self.count += 1
        self.last, self.tier = i, (gen,state)
        if self.count >= self.spacing:
            size = self.plan[len(self.events)]
            self.hidden.update((i+n+1)&MASK for n in range(size))
            self.active = dict(kind=state, generation=gen, size=size, before=i,
                               samples=0, states=Counter())
            self.events.append(self.active)
            self.count = 0

    def scores(self):
        from geometry_v11.studio.cadence import interval
        rows = []
        for x in self.events:
            report = {k:x[k] for k in ("before","kind","size","samples","states")}
            report.update(recovered="done" in x, isolated=False)
            if "interrupted" in x:
                report["generation_interrupted_at"] = x["interrupted"]
            if "first" in x:
                a, n = x["before"], x["size"]
                first = x["first"]
                ok = (first-a)&MASK == n+1 and "interrupted" not in x
                cover = [(a+j)&MASK for j in range(n+2)]
                ok = ok and all(i in self.received for i in cover)
                if ok:
                    stamps = [self.received[i] for i in cover]
                    require(stamps[-1][0] == x["first_rx"], "unexpected chronology")
                    ok = all(t0 < t1 and interval((c1-c0)&0xffffffffffffffff,1,42)
                             for (t0,c0),(t1,c1) in zip(stamps,stamps[1:]))
                report.update(first=first, first_state=x["first_state"], isolated=ok)
            if "done" in x:
                delay = x["decision"]-x["first_rx"]
                require(0 <= delay < 4., "delay out of bounds")
                report.update(done=x["done"], recovery_ms=round(delay*1000.,3),
                              frame_span=1+((x["done"]-x["first"])&MASK))
            rows.append(report)

        def summary(cases):
            delays = [r["recovery_ms"] for r in cases if r["recovered"]]
            good = [r["recovery_ms"] for r in cases if r["isolated"] and r["recovered"]]
            return dict(attempted=len(cases), recovered=len(delays),
                        receiver_restarts=sum("generation_interrupted_at" in r for r in cases),
                        isolated=sum(r["isolated"] for r in cases),
                        isolated_recovered=len(good),
                        within_100ms=sum(t<=100. for t in delays),
                        within_250ms=sum(t<=250. for t in delays),
                        p50_p95_max_ms=np.round(np.percentile(delays,[50,95,100]),3).tolist()
                        if delays else None)

        by_type = {kind+str(n):summary([r for r in rows if r["kind"]==kind and r["size"]==n])
                   for kind,n in sorted({(r["kind"],r["size"]) for r in rows})}
        return dict(planned=list(self.plan), spacing=self.spacing, finished=self.finished.is_set(),
                    received=len(self.received), states=dict(self.stats), masked=len(self.hidden),
                    actually_received=len(self.hidden.intersection(self.received)),
                    summary=by_type, trials=rows)


def exercise(proof, repeats, limit, spacing=8, sizes=SIZES):
    from selection import data, current_trial
    from prove_live import session, cloud_input
    from geometry_v11.studio.stream import Stream
    from geometry_v11.v19 import session as controller
    from geometry_v11.studio import cadence

    require(8 <= limit <= 180, "limit")
    current_trial(data(proof))
    binding, geom, grid = session(proof)
    require(cadence.speed(geom)==42 and geom.wire.epoch==99, "use E99 42 mode")
    campaign = Campaign(repeats, sizes=sizes, spacing=spacing)
    with cloud_input.live(geom, grid, reader="iocp", transport=binding["transport"],
                          on_frame=campaign.receipt) as rx:
        with Stream(Masked(rx, campaign.hidden), geom, campaign.observe, automatic=True, chart=True,
                    registration_grid=grid,refinement="refine",split_surface=True) as service:
            until = time.perf_counter()+limit
            while not campaign.finished.wait(.04) and time.perf_counter() < until:
                require(not rx.closed and not service.fault and service.worker.is_alive(),
                        "station error")
            require(not service.fault and not rx.closed, "receiver stopped")
        evidence=service.auto.report()
    current_trial(data(proof))
    results=campaign.scores()
    print("Host masking only, no throughput claim",results["finished"],results["summary"])
    print("masked/actually received",results["masked"],results["actually_received"],
          "states",results["states"])
    save("injected_recovery",dict(proof=proof, type="host_frame_withholding", numeric_only=True,
         metric_accuracy=False, natural_losses=False, qualifies_rate=False,
         receiver=binding["receive_proof"], experiment=sha(Path(__file__)),
         controller=sha(Path(controller.__file__)), pose_kernel=evidence.get("pose_kernel_sha256"),
         change_kernel=evidence.get("change_kernel_sha256"),
         counts=evidence["counts"], **results))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("proof")
    parser.add_argument("--repeats",type=int,default=3)
    parser.add_argument("--limit",type=int,default=45)
    parser.add_argument("--spacing",type=int,default=8,help="required consecutive observations before loss")
    parser.add_argument("--sizes",nargs="+",type=int,choices=SIZES,default=SIZES)
    args=parser.parse_args()
    exercise(args.proof,args.repeats,args.limit,args.spacing,args.sizes)
