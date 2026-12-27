"""Real stationary surface-edge diagnostic. No files with frames or box truth.

Only a disjoint set of 32 sensor pairs can vote. Admission uses the unchanged
8-exposure production nominator and a further 24 independent motion challenges.
No output is eligible for measurement or for a rate qualification.
"""
import argparse
from collections import Counter
from pathlib import Path
import time

import dev_roll as d
import reentry_compare as rc
from geometry_v11 import measure
from geometry_v11.v19 import acquire, calibration_only

np = d.np
N = 32
GROUP = 8
MASK = (1 << 32) - 1
PROFILE = ("calib_id", "cfg_epoch", "generation", "rx_epoch", "width", "height", "flags")


def continues(a, b):
    return (all(a[k] == b[k] for k in PROFILE) and (b["frame_id"]-a["frame_id"]) & MASK == 1
            and rc.cadence.interval((b["certificate"]["tick"]-a["certificate"]["tick"])
                                    & ((1 << 64)-1), 1, 42))


class Capture(rc.replay.Tap):
    def __call__(self, frame):
        with self.lock:
            if not self.armed:
                return
            row = dict(frame, rx_epoch=self.view.epoch)
            if self.window and not continues(self.window[-1], row):
                self.window.clear()
                self.breaks += 1
            self.window.append(row)
            if len(self.window) == N:
                self.armed = False
                self.ready.set()

    def take(self):
        with self.lock:
            d.require(self.ready.is_set() and len(self.window) == N, "incomplete_stationary_sample")
            rows, self.window = self.window, []
            return rows


def checked(rows, geom):
    d.require(len(rows)==N and all(continues(a,b) for a,b in zip(rows, rows[1:])),
              "not_contiguous")
    d.require(len({r["crc32"] for r in rows})==N, "repeated_packet")
    raw, eyes = [], []
    for start in range(0, N, GROUP):
        arrays, keys = acquire.verified(geom, rows[start:start+GROUP])
        raw.extend(arrays)
        eyes.extend(keys)
    d.require(len(raw)==N and all(not r.flags.writeable and r.flags.c_contiguous for r in raw)
              and len(eyes)==N and all(len(k)==2 for k in eyes)
              and all(len(set(col))==N for col in zip(*eyes)), "invalid_storage_or_repeated_eye")
    return tuple(raw), tuple(eyes[:GROUP])


def vote(probe, rows):
    """The 24 held-out updates must stay near the first fit, not just each other."""
    base = np.asarray(probe.lock.engine.nominal, float)[:, :6]
    d.require(base.shape==(2,6,2) and np.isfinite(base).all(), "invalid_projection")
    previous = base
    peak, minimum = 0., None
    for index, row in enumerate(rows, start=1):
        try:
            face = probe.challenge(measure.planes(row), row)
        except measure.NUMERIC as exc:
            return dict(status="motion_or_coverage", rejected_at=index, reason=str(exc)[:72])
        d.require(face["frame"] == measure.identity(row) and face["method"] == "observed_facets"
                  and "dims" not in face and not face["accuracy_verified"], "stale_response")
        uv = np.asarray((face["left"], face["right"]), float)
        d.require(uv.shape==base.shape and np.isfinite(uv).all() and len(face["measured"])==2
                  and min(face["measured"]) >= 8 and face["lines"] >= 4, "invalid_correspondence")
        change = max(float(np.linalg.norm(uv-origin,axis=2).max()) for origin in (previous,base))
        peak = max(peak,change)
        if change > 1.5:
            return dict(status="unsteady_projection", rejected_at=index, peak_px=peak)
        pair = min(face["measured"])
        minimum = int(pair if minimum is None else min(pair,minimum))
        previous = uv
    d.require(len(rows)==N-GROUP, "incomplete_confirmation")
    return dict(status="static", peak_px=peak, min_votes=minimum)


def window(geom, rays, rows, reader):
    raw, keys = checked(rows, geom)
    trace, slots = {}, []
    solid, reason, _ = acquire.initialize(geom, rows[:GROUP], rays, trace=trace,
                      refinement="refine", temporal_guard=True, facet_slot=slots)
    base = dict(first=rows[0]["frame_id"], last=rows[-1]["frame_id"])
    if solid is not None or not slots:
        return dict(base,status="metric_withheld" if solid is not None else "no_nomination",
                    reason=trace.get("facets_error") or trace.get("walls_error") or reason)
    d.require(len(slots)==1 and slots[0].eye_keys==keys and slots[0].guard is not None,
              "missing_protected_anchor")
    probe = slots[0]
    points = np.array(probe.lock.engine.start, dtype=float, copy=True)
    d.require(points.shape==(8,3) and np.isfinite(points).all(), "invalid_nomination")
    points.flags.writeable = False
    verdict = vote(probe, rows[GROUP:])
    if verdict["status"] == "static":
        result = reader(raw, measure.camera(geom), points)
        d.require(result["schema"]=="dim-contour-1" and result["diagnostic_only"] is True
                  and set(result["edges"])=={"2-3","4-5"}, "invalid_diagnostic")
        verdict["observation"] = result["edges"]
    return base | verdict


def summary(events):
    counts, joint = Counter(), Counter()
    for event in events:
        counts[event["status"]]+=1
        if event["status"]=="static":
            pair = tuple(event["observation"][side]["status"] for side in ("2-3","4-5"))
            joint[" / ".join(pair)]+=1
    d.require(sum(joint.values()) == counts["static"] and sum(counts.values()) == len(events),
              "missed_outcome")
    return dict(total=len(events), nominations=counts, statuses=joint,
                both=joint["supported_line / supported_line"])


def run(proof, count):
    import dim_contour_study as edge

    def source():
        return rc.files(None) | d.version(Path(__file__).resolve(), Path(rc.__file__).resolve(),
                                         Path(edge.__file__).resolve())

    d.require(1<=count<=96 and rc.native.connect(), "unavailable")
    rc.current_trial(rc.data(proof))
    binding, geom, grid = rc.session(proof)
    d.require(rc.cadence.speed(geom)==42 and geom.wire.epoch==99 and binding["transport"]=="OSR3",
              "unexpected_firmware")
    rc.burst_fast.connect()
    stamp = source()
    rays, tap, seen, events = rc.Rays(grid), Capture(), set(), []
    d.require(calibration_only.prepare(rays), "no_rays")
    with rc.osr3_live.live(geom, grid, reader="iocp", transport=binding["transport"],
                           on_frame=tap) as rx:
        tap.view = rx
        for index in range(count):
            tap.arm()
            until = time.perf_counter()+12.
            while not rx.closed and not tap.ready.wait(.04) and time.perf_counter()<until:
                rx.drain()
            d.require(not rx.closed and tap.ready.is_set(), "no_32_frame_window")
            rows = tap.take()
            d.require(not seen.intersection(r["frame_id"] for r in rows), "sample_overlap")
            seen.update(r["frame_id"] for r in rows)
            events.append(window(geom, rays, rows, edge.inspect))
            del rows
            rx.drain()
            if (index+1)%16==0:
                print("windows",index+1,flush=True)
    rc.current_trial(rc.data(proof))
    d.require(not rx.failure and len(seen)==count*N and source()==stamp, "interrupted")
    totals = summary(events)
    print(totals)
    d.save("dim_contour", dict(proof=proof, witness=binding["receive_proof"], source=stamp,
           summary=totals, events=events, resets=tap.breaks, numeric_only=True,
           qualifies_rate=False, metric=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("proof")
    parser.add_argument("--count",type=int,default=32)
    run(**vars(parser.parse_args()))
