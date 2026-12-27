"""Read-only disambiguation study for E99 cold starts, never returns measurements.

Study only the geometry that production actually queried. Each proposition
sees the same eight exposures and the same global masks. Do not change a
candidate or a decision, choose a different peak, or save images or vertices.
"""
import argparse
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import dev_roll as d
import grazing_support as ground
import light_repeat as light
import precision_benchmark as bench
import wall_groups as groups
from prove_live import session
from selection import current_trial, data
from geometry_v11 import measure, panels
from geometry_v11.field_lab import panel
from geometry_v11.optics import native, support
from geometry_v11.quality.scoped_motion import Rays
from geometry_v11.studio import cadence
from geometry_v11.v19 import acquire, burst_fast, calibration_only, osr3_live, wall_fast
from geometry_v11.v19 import discover_planes as walls

np, cv2 = d.np, d.cv2


def sources():
    more = [Path(m.__file__).resolve() for m in (ground, groups, light)]
    return bench.source() | d.version(Path(__file__).resolve(), *more,
                                    *(d.DRIVER/s for s in ("selection.py","prove_live.py")))


def statistics(grey, q, mask, xy, expected, sense):
    """Vertical offsets in rectified surface coordinates. The last dimension
    of xy is [inside, edge-, edge+, outside]. Ignore unmatched pixels.
    """
    a, b = grey
    changes = np.column_stack([a[:,2]-a[:,1], b[:,2]-b[:,1]])*sense
    agree = (changes[:,0]*changes[:,1] > 0)
    signal = agree*np.sign(changes[:,0])*np.min(abs(changes),axis=1)
    polarity = 1 if np.count_nonzero(signal>8.) >= np.count_nonzero(signal < -8.) else -1
    keep = signal*polarity > 8.
    row = dict(polarity=polarity, paired=keep.mean(),
               arcs=[float(np.mean(v)) for v in np.array_split(keep,5)])
    for suffix, index in (("in",0),("out",3)):
        x,y = xy[:,index].T
        err = q[y,x].astype(float)/64.-expected[:,index]
        good = mask[y,x]
        row[suffix] = dict(occupied=good.mean(), near=(good & (abs(err)<.45)).mean(),
                           behind=(good & (err < -.9)).mean(), ahead=(good & (err > .9)).mean(),
                           transfer=float(np.median(abs(a[:,index]-b[:,index]))))
    return row


def flank_evidence(ev, pixels, args, peak):
    _, cam, surface, rotation, lo, hi, axis, side, _ = args
    d.require(axis == 1 and side in (-1,1), "vertical span only")
    line = np.linspace(lo[0], hi[0], 65)[3:-3]
    chart = np.empty((len(line), 4, 2))
    chart[:,:,0] = line[:,None]
    chart[:,:,1] = peak + side*np.array([-8.,-1.5,1.5,8.])
    xyz = surface.center + surface.scale*chart@(surface.basis@rotation).T
    eyes = [panels.project(xyz, cam, i).astype("f") for i in (0,1)]
    if not all(((p >= 1) & (p < [638,478])).all() for p in eyes):
        return dict(censored="boundary")
    xy = np.rint(eyes[0]).astype(int)
    u,v = xy.transpose(2,0,1)
    n = surface.normal
    # Evaluate the plane at the exact native ray (not interpolated z).
    expected = ((u-cam["cx"])/cam["fx"]*n[0]+(v-cam["cy"])/cam["fy"]*n[1]+n[2])
    expected = expected * (cam["fx"]*cam["baseline_mm"]/surface.distance) + cam["d_cx"]
    halves = []
    for i in (1,2):
        grey = [cv2.remap(np.asarray(stack[i-1], dtype="f"), uv, None, cv2.INTER_LINEAR)
                for stack,uv in zip(pixels, eyes, strict=True)]
        halves.append(statistics(grey, ev.med[i], ev.pairs[i], xy, expected, side))
    return dict(halves=halves)


def borders(ev, raw, requests):
    if not requests:
        return []
    pixels = [np.stack([a[name] for a in raw]).reshape(2,4,480,640).mean(axis=1,dtype="f")
              for name in ("left","right")]
    result = []
    for args, peaks in requests:
        _,_,_,_,lo,hi,axis,side,_ = args
        row = dict(edge="base" if side < 0 else "cap", peaks=[])
        origin = (lo if side<0 else hi)[axis]
        for index,(x,score) in enumerate(peaks[:2]):
            if index and score < .90*peaks[0][1]:
                break
            cue = flank_evidence(ev,pixels,args,x)
            row["peaks"].append(dict(outward=(x-origin)*side, rank=score, **cue))
        result.append(row)
    return result


def separation(hypotheses, uv, rays, depth, ev, cam):
    fb = cam["fx"]*cam["baseline_mm"]
    original = [face for _, face in hypotheses]
    main = max(range(len(original)), key=lambda i:len(original[i].xyz))
    anchor = original[main].xyz
    result = []
    for group, eligible in groups.components(uv, hypotheses):
        try:
            walls.partition([hypotheses[i] for i in group], uv, rays, depth, ev, cam, verify=wall_fast.confirm)
        except measure.NUMERIC as exc:
            cause = str(exc)[:64]
        else:
            continue
        row = dict(size=len(group), cells=len(eligible), main=main in group, cause=cause)
        try:
            groups.apart(anchor, rays[eligible]*(fb/depth[eligible,None]), cam)
        except measure.NUMERIC as exc:
            row["separation"] = str(exc)[:64]
        else:
            row["separation"] = "remote"
        result.append(row)
    return result


@contextmanager
def observe(state):
    saved = panel.scan, support.fit, walls.partition, panel.field_edges.peak_list

    def scan(*args, **kwargs):
        if len(args) != 9 or args[6] != 1:
            return saved[0](*args, **kwargs)
        def peaks(*terms):
            rows = saved[3](*terms)
            state["requests"].append((args,rows))
            return rows
        with patch.object(panel.field_edges, "peak_list", peaks):
            return saved[0](*args, **kwargs)

    def floor(ev,cam,motion,**kwargs):
        state["source"] = ev,cam,motion
        return saved[1](ev,cam,motion,**kwargs)

    def partition(*args,**kwargs):
        state["partition"] = args
        return saved[2](*args,**kwargs)

    with patch.object(panel,"scan",scan), patch.object(support,"fit",floor), \
            patch.object(walls,"partition",partition):
        yield
    d.require(saved == (panel.scan,support.fit,walls.partition,panel.field_edges.peak_list),"hook escaped")


def audit(geom, rays, rows):
    raw, _ = acquire.verified(geom,rows)
    evidence, trace, slots = dict(requests=[]), {}, []
    with observe(evidence):
        closed, reason, _ = acquire.initialize(geom,rows,rays,trace=trace,refinement="refine",
                                   temporal_guard=True,facet_slot=slots)
    status = "closed" if closed is not None else ("open" if slots else
             (trace.get("facets_error") or trace.get("walls_error") or reason))
    report = dict(status=status, moving=trace.get("motion",2.)>1.)
    if "source" not in evidence:
        return report
    ev, cam, motion = evidence["source"]
    if trace.get("walls_error") in ("unstable_wall","unsupported_secondary") and "partition" in evidence:
        report["partition"] = separation(*evidence["partition"])
    if trace.get("floor_error") or reason == "wall_or_ceiling":
        log = {}
        try:
            _, g = ground.fit(ev,cam,motion,trace=log)
        except measure.NUMERIC as exc:
            report["ground"] = dict(reason=str(exc)[:64])
        else:
            report["ground"] = dict(down_deg=g["down_deg"],common=int(g["common_cells"]))
    report["borders"] = borders(ev,raw,evidence["requests"])
    return report


def run(proof, count):
    d.require(native.connect() and 1<=count<=100, "requirements")
    current_trial(data(proof))
    binding, geom, grid = session(proof)
    d.require(cadence.speed(geom)==42 and geom.wire.epoch==99 and binding["transport"]=="OSR3",
              "unsupported sensor")
    burst_fast.connect()
    frozen = sources()
    tap, seen, events, rays = light.Tap(), set(), [], Rays(grid)
    d.require(calibration_only.prepare(rays), "geometry unavailable")
    with osr3_live.live(geom, grid, reader="iocp", transport=binding["transport"], on_frame=tap) as rx:
        tap.view = rx
        for _ in range(count):
            tap.arm()
            end = perf_counter()+12.
            while not tap.ready.wait(.04) and not rx.closed and perf_counter()<end:
                rx.drain()
            d.require(not rx.closed and tap.ready.is_set(), "no complete window")
            rows = tap.take()
            d.require(all(r["frame_id"] not in seen for r in rows), "overlap")
            seen.update(r["frame_id"] for r in rows)
            events.append(audit(geom,rays,rows))
            del rows
            rx.drain()
    current_trial(data(proof))
    d.require(not rx.failure and len(seen)==count*8 and frozen==sources(), "interrupted")
    counts = Counter(a["status"] for a in events)
    print(counts)
    d.save("front_evidence",dict(proof=proof, witness=binding["receive_proof"],source=frozen,
           numeric_only=True,diagnostic_only=True,qualifies_rate=False,metric=False,
           counts=counts,events=events,resets=tap.breaks))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("proof")
    p.add_argument("--count",type=int,default=30)
    run(**vars(p.parse_args()))
