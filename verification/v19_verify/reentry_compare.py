"""Paired cold-start diagnostics for measured open faces on one live source.

No persistence of camera buffers, no publishing, no extrapolation of any
metric dimension or rate.  In a dedicated single-solver process, replay
each contiguous 24-frame window once per predeclared method. No candidate
can borrow another method's result, or see the last 16 in its first fit.
"""
import argparse
from collections import Counter
from contextlib import contextmanager, nullcontext
from pathlib import Path
import time
from unittest.mock import patch

import dev_roll as d
import precision_benchmark as control
import probe_replay as replay
import wall_nominee_study as spatial
from selection import current_trial, data
from prove_live import session
from geometry_v11 import measure
from geometry_v11.optics import native
from geometry_v11.quality.scoped_motion import Rays
from geometry_v11.studio import cadence
from geometry_v11.v19 import acquire, burst_fast, osr3_live, wall_fast

np = d.np
POLICIES = ("original", "center", "medoid")


def files(detail):
    modules = [replay, spatial] + ([detail] if detail else [])
    return control.source() | d.version(Path(__file__).resolve(),
              *(Path(m.__file__).resolve() for m in modules),
              *(d.DRIVER/name for name in ("light_repeat.py", "selection.py", "prove_live.py")))


@contextmanager
def record(name, measurements):
    """Bench-only dependency replacement; never imported by the station."""
    require = d.require
    require(name in POLICIES, "policy")
    original, confirm = wall_fast.tiles, wall_fast.confirm
    start = time.perf_counter()
    clock = [start]
    phases = measurements["phase_ms"] = {}
    stats = measurements["fit_rejections"] = Counter()
    def mark(key):
        now = time.perf_counter()
        phases[key] = phases.get(key, 0.) + (now-clock[0])*1000.
        clock[0] = now

    def choose(ev, cam):
        answer = original(ev, cam) if name == "original" else spatial.tiles(ev, cam, name)
        measurements["occupied"] = int(len(answer[0]))
        return answer

    def fit(ids, uv, rays, depth, ev, cam):
        try:
            return confirm(ids, uv, rays, depth, ev, cam)
        except measure.NUMERIC as error:
            reason = str(error)[:72]
            stats[reason] += 1
            if reason == "unstable_wall":
                x, y = uv[ids].T
                n, h, _ = wall_fast._pencil(np.column_stack([x, y, depth[ids]+cam["d_cx"]]), cam)
                expect = cam["fx"]*cam["baseline_mm"]*(rays[ids]@n)/h
                result = []
                for i in (1, 2):
                    mask = ev.pairs[i,y,x]
                    err = abs(ev.med[i,y,x]/64.-cam["d_cx"]-expect)
                    result.append(dict(available=int(mask.sum()), required=max(8,.60*len(ids)),
                        median_px=float(np.median(err[mask])) if mask.any() else None))
                measurements["last_unstable"] = dict(size=len(ids), halves=result)
            raise

    with patch.object(wall_fast, "tiles", choose), patch.object(wall_fast, "confirm", fit):
        yield mark
    require(wall_fast.tiles is original and wall_fast.confirm is confirm, "leaked patch")


def score(name, geom, rays, rows, detail):
    report, trace, slots = {}, {}, []
    with record(name, report) as checkpoint:
        solid, reason, ms = acquire.initialize(geom, rows[:8], rays, trace=trace, refinement="refine",
                              temporal_guard=True, checkpoint=checkpoint, facet_slot=slots)
    report.update(duration_ms=round(ms,3), floor=trace.get("floor_error","measured"),
                  wall=trace.get("walls_error"), facet=trace.get("facets_error"))
    report["phase_ms"] = {k:round(v,3) for k,v in report["phase_ms"].items()}
    if solid is not None or not slots:
        report["status"] = "metric_withheld" if solid is not None else (
            trace.get("facets_error") or trace.get("walls_error") or reason or "unresolved")
        return report
    d.require(len(slots)==1 and len(slots[0].eye_keys)==8, "candidate not verified")
    probe = slots[0]
    report.update(status="open", protected=bool(probe.guard is not None))
    previous, errors, hits, counts = None, Counter(), [], []
    for index, row in enumerate(rows[8:]):
        try:
            with (detail.diagnostics(probe, report.setdefault("detail", {}))
                  if detail is not None else nullcontext()):
                face = probe.challenge(measure.planes(row), row)
        except measure.NUMERIC as err:
            errors[str(err)[:72]] += 1
            previous = None
            hits.append(False)
            continue
        d.require(face["frame"] == measure.identity(row) and "dims" not in face, "binding")
        now = np.asarray((face["left"], face["right"]))
        d.require(now.shape==(2,6,2) and np.isfinite(now).all(), "vertices")
        hits.append(previous is not None and np.linalg.norm(now-previous,axis=2).max()<=1.5)
        counts.append(min(face["measured"]))
        previous = now
    # Statistics intentionally include late recoveries of a fixed proposal.
    # These do not represent the session state machine's actual publications.
    report.update(rejected=errors, votes=hits, adjacent=int(sum(hits)),
                  first_pair=int(hits.index(True)+2+7) if any(hits) else None,
                  min_votes=int(min(counts)) if counts else None)
    return report


def window(geom, rays, rows, detail, methods):
    d.require(len(rows)==24 and len({f["crc32"] for f in rows})==24, "missing exposure")
    for a,b in zip(rows, rows[1:]):
        d.require((b["frame_id"]-a["frame_id"]) & 0xffffffff == 1 and
                  a["rx_epoch"]==b["rx_epoch"] and a["generation"]==b["generation"] and
                  cadence.interval((b["certificate"]["tick"]-a["certificate"]["tick"])
                                   & 0xffffffffffffffff,1,42), "gap")
    keys = [k for i in (0,8,16) for k in acquire.verified(geom,rows[i:i+8])[1]]
    d.require(len(keys)==24 and all(len(set(x))==24 for x in zip(*keys)), "repeated eye")
    output = {name:score(name,geom,rays,rows,detail) for name in methods}
    return dict(first=rows[0]["frame_id"],last=rows[-1]["frame_id"],results=output)


def summarize(events, methods):
    total = {}
    for name in methods:
        items = [row["results"][name] for row in events]
        accept = [x for x in items if x["status"]=="open"]
        wins = Counter(x["status"] for x in items)
        total[name] = dict(decisions=wins, observed=len(items),
              adjacent=sum(x["adjacent"] for x in accept),
              first_ten=sum(x["first_pair"]==10 for x in accept),
              potential=15*len(items), any_pair=sum(bool(x["adjacent"]) for x in accept),
              initial_median_ms=round(float(np.median([x["duration_ms"] for x in items])),3))
    return total


def run(proof, count, details=False):
    d.require(1<=count<=80 and native.connect(), "requirements")
    current_trial(data(proof))
    binding, geom, grid = session(proof)
    d.require(cadence.speed(geom)==42 and geom.wire.epoch==99 and
              binding["transport"] in ("OSR2","OSR3"),"unexpected firmware")
    burst_fast.connect()
    detail = None
    if details:
        import probe_failure_study as detail
    methods = POLICIES[:1] if details else POLICIES
    stamp = files(detail)
    rays, tap, seen, events = Rays(grid), replay.Window(), set(), []
    with osr3_live.live(geom, grid, reader="iocp", transport=binding["transport"],
                        on_frame=tap) as rx:
        tap.view = rx
        for index in range(count):
            tap.arm()
            end = time.perf_counter() + 12.
            while not tap.ready.wait(.04) and not rx.closed and time.perf_counter()<end:
                rx.drain()
            d.require(not rx.closed and tap.ready.is_set(), "no complete window")
            rows = tap.take()
            d.require(all(r["frame_id"] not in seen for r in rows), "overlap")
            seen.update(r["frame_id"] for r in rows)
            # A rotating order keeps cold starts from favouring one challenger.
            k = index%len(methods)
            events.append(window(geom,rays,rows,detail,methods[k:]+methods[:k]))
            del rows
            rx.drain()
    current_trial(data(proof))
    d.require(not rx.failure and len(seen)==count*24 and files(detail)==stamp, "capture interrupted")
    summary = summarize(events,methods)
    for name in methods:
        print(name, summary[name])
    d.save("reentry_pairs",dict(proof=proof,witness=binding["receive_proof"],summary=summary,
           methods=methods,source=stamp,numeric_only=True,qualifies_rate=False,
           metric=False, events=events,reset_during_capture=tap.breaks))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("proof")
    p.add_argument("--count",type=int,default=18)
    p.add_argument("--details",action="store_true",help="only original, with numeric failure counters")
    run(**vars(p.parse_args()))
