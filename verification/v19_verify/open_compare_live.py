"""Compare the two open-fold solvers on identical sequential hardware exposures.

Never opens a replay or accepts a reference size. A rejected nomination stays
in the denominator. The timer here excludes acquisition and publication.
"""
import argparse
from collections import Counter
from pathlib import Path
import time

from dev_roll import require, np, save
from dev_pixels import sha
from selection import current_trial, data
from prove_live import session, cloud_input
from light_repeat import Tap
from geometry_v11 import measure
from geometry_v11.optics import native
from geometry_v11.quality import scoped_motion
from geometry_v11.v19 import acquire, pose_kernel, probe_backend, fast_track, flank


class Sixteen(Tap):
    def __call__(self, frame):
        with self.lock:
            if not self.armed:
                return
            now = dict(frame, rx_epoch=self.view.epoch)
            if self.window:
                old = self.window[-1]
                if (((now["frame_id"]-old["frame_id"])&0xffffffff) != 1 or
                    now["generation"] != old["generation"] or now["rx_epoch"] != old["rx_epoch"]):
                    self.window.clear()
                    self.breaks += 1
            self.window.append(now)
            if len(self.window) == 16:
                self.armed = False
                self.ready.set()

    def take(self):
        with self.lock:
            require(self.ready.is_set() and len(self.window) == 16, "not complete")
            rows, self.window = self.window, []
            return rows


def versions():
    return {p.name: sha(p) for p in (Path(__file__), pose_kernel.SOURCE, *(Path(m.__file__)
            for m in (pose_kernel, probe_backend, fast_track, acquire, native, flank)))}


def nominate(geom, rays, rows, tracker, counts):
    offers = []
    trace = {}
    solid, error, _ = acquire.initialize(geom, rows, rays, trace=trace, refinement="refine",
                    uprights=True, compact=False, temporal_guard=True, facet_slot=offers)
    if not offers:
        return None, "closed_model" if solid else trace.get("facets_error", error)
    require(len(offers) == 1 and not solid and error and len(offers[0].eye_keys)==8,
            "invalid nomination")
    if tracker is not None:
        probe_backend.install(offers[0].lock.engine, tracker, counts)
    return offers[0], "nominated"


def compare(geom, rays, rows, kernel, tracker, counts):
    from geometry_v11.studio import cadence
    for block in (rows[:8], rows[4:12], rows[8:]):
        acquire.verified(geom, block)
    require(len({f["crc32"] for f in rows}) == 16, "duplicate exposure")
    require(all(len(set(x)) == 16 for x in zip(*(acquire.eye_keys(f) for f in rows), strict=True)),
            "duplicate eye")
    require(cadence.speed(geom)==42 and len({r["rx_epoch"] for r in rows})==1,
            "unexpected relay")
    record=dict(first=rows[0]["frame_id"], last=rows[-1]["frame_id"], trials=[])
    a, reason = nominate(geom, rays, rows[:8], tracker, counts)
    record["result"] = reason
    if a is None:
        return record
    b, alt = nominate(geom, rays, rows[:8], tracker, counts)
    require(a is not b and b is not None and reason == alt and
            pose_kernel.install_open(b, kernel, counts), "nomination mismatch")
    for i, f in enumerate(rows[8:]):
        data = measure.planes(f)
        models, reasons, elapsed = {}, {}, {}
        order = (("numpy", a), ("native", b))
        for key, solver in (order if i%2==0 else order[::-1]):
            start=time.perf_counter()
            try:
                models[key]=solver.challenge(data,f)
                reasons[key]="observed_facets"
            except measure.NUMERIC as exc:
                reasons[key]=str(exc)[:72]
            elapsed[key]=round(1000.*(time.perf_counter()-start),4)
        row = dict(number=f["frame_id"], reasons=reasons, challenge_ms=elapsed)
        require(reasons["numpy"] == reasons["native"], "different decision on same exposure")
        if models:
            one, two=models["numpy"],models["native"]
            require(set(one)==set(two) and one["method"]==two["method"]=="observed_facets"
                    and not one["accuracy_verified"] and not two["accuracy_verified"] and
                    one["frame"]==two["frame"]==measure.identity(f) and
                    one["measured"]==two["measured"] and
                    not any(k in one for k in ("dims","volume","rig_range_mm","volume_l")),
                    "changed provenance")
            errors = {}
            for k in ("left","right","corners","uncertainty_mm"):
                errors[k]=float(np.max(abs(np.asarray(one[k])-np.asarray(two[k]))))
                require(np.isfinite(errors[k]) and errors[k] < 1.e-6, "solver delta")
            row["max_abs"]=errors
        record["trials"].append(row)
    return record


def exercise(proof, count):
    current_trial(data(proof))
    binding, geom, grid=session(proof)
    kernel, tracker=pose_kernel.connect(), fast_track.connect()
    require(1<=count<=16 and native.connect() and kernel is not None and geom.wire.epoch==99,
            "hardware and native kernel required")
    start=versions()
    tap, rays=Sixteen(),scoped_motion.Rays(grid)
    counts, records, seen=Counter(),[],set()
    with cloud_input.live(geom, grid, reader="iocp", transport=binding["transport"],
                          on_frame=tap) as rx:
        tap.view=rx
        for _ in range(count):
            tap.arm()
            deadline=time.perf_counter()+10.
            while not tap.ready.wait(.02) and not rx.closed and time.perf_counter()<deadline:
                rx.drain()
            require(tap.ready.is_set() and not rx.closed, "no uninterrupted exposure group")
            rows = tap.take()
            require(all(f["frame_id"] not in seen for f in rows), "overlapping windows")
            seen.update(f["frame_id"] for f in rows)
            record=compare(geom, rays, rows, kernel, tracker, counts)
            del rows
            records.append(record)
            print(record["first"],record["result"],len(record["trials"]),flush=True)
            rx.drain()
    current_trial(data(proof))
    require(start==versions(), "source drift")
    trials=[t for r in records for t in r["trials"]]
    timing={k:np.round(np.percentile([t["challenge_ms"][k] for t in trials],[50,95,100]),4).tolist()
            for k in ("numpy","native")} if trials else {}
    print("trials",len(trials),"visible",sum("max_abs" in t for t in trials),
          "p50/p95/max ms",timing,"solver calls",dict(counts))
    save("paired_open",dict(proof=proof, receiver=binding["receive_proof"], sources=start,
                            library=kernel.digest, statistics=counts, windows=records,
                            timing_ms=timing, interruptions=tap.breaks, qualifies_rate=False,
                            metric_accuracy=False,numeric_only=True))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("proof")
    parser.add_argument("--count",type=int,default=4)
    args=parser.parse_args()
    exercise(args.proof,args.count)
