"""Synthetic, functional recovery from authentic E99 receiver events.

Use only analytic stereo renders. wire_discontinuity drives the IOCP reader's
normal batch/assembly/relay path from RAM, not Windows socket completions.
Consume its admissions separately: only the host arrival time is rebased.
Waiting for the real asynchronous fit after exposure eight gives a minimum
fresh-frame count, never an observed recovery latency, speed or accuracy.
"""
from collections import deque
from concurrent.futures import Future
from contextlib import closing
import time
import unittest
from unittest.mock import patch

if __name__ == "__main__":
    import ctypes
    import os
    from track_limits import restrict
    restrict()
    if os.name == "nt":
        if not ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x4000):
            raise RuntimeError("cannot set this synthetic process below normal")

import wire_discontinuity as wire
from geometry_v11 import measure
from geometry_v11.v19 import fast_track, track_session


def receive(mode, count, holes, *, move_at=None, **options):
    """Keep immutable admitted frames, never the image data of rejected packets."""
    events = []

    class MovingBox(wire.Source):
        def records(self, step, seq, tick):
            if step == move_at:
                # Translate the actual cuboid before stereo projection,
                # confidence, XYZ, packetization and the pristine control.
                self.left = wire.rays.Scene().render(offset_px=2)
            return super().records(step, seq, tick)

    def admitted(event, view, geom, grid):
        nonlocal calibration
        calibration = geom, grid
        events.append((event, view.ring[-1] if view.ring else None))

    calibration = None
    with patch.object(wire, "Source", MovingBox):
        report = wire.run(mode, count, holes, boundary="mixed", observe=admitted, **options)
    wire.require(report["clean_control"] == count and report["fast_packets"] > 0
                 and report["closed"] and not report["socket"] and not report["hardware"],
                 "unverified synthetic ingress")
    return calibration, events, report


class Consumer:
    def __init__(self, geom, grid):
        self.auto = track_session.Automatic(geom, grid, refinement="refine", temporal_guard=True,
                                            open_faces=True, kernels=fast_track.connect())
        self.ring = deque(maxlen=8)

    def close(self):
        self.auto.close()

    def update(self, event, source):
        # The relay and synthetic consumer run in separate phases. Blocking
        # the publisher inside an RX callback would cause a false timeout.
        frame = dict(source, seconds=time.perf_counter())
        self.ring.append(frame)
        cert = frame["certificate"]
        meta = dict(measure.describe(frame), rx_generation=event["view_gen"],
                    loc_ok=cert["loc_ok"], loc_error=cert["loc_error"],
                    origin="synthetic", live=False, capture_class=42)
        args = tuple(self.ring), meta, measure.planes(frame)
        return self.auto.update(*args), args


class Reacquire(unittest.TestCase):
    def retired(self, auto):
        for name in ("live", "stamp", "geometry", "rest_origin", "preview", "preview_id",
                     "preview_uv", "preview_veto", "published_at"):
            self.assertIsNone(getattr(auto, name), name)
        self.assertFalse(auto.anchors)
        self.assertEqual((auto.votes, auto.run, auto.recheck_left), (0, 0, 0))

    def segment(self, consumer, events):
        """Check the full publication sequence, not merely the eventual result."""
        auto = consumer.auto
        first = events[0][0]
        for k, (event, frame) in enumerate(events, 1):
            self.assertEqual((event["event"], event["view_gen"], event["decoder_gen"], event["ring"]),
                             ("frame", first["view_gen"], first["decoder_gen"], min(k, 8)))
            self.assertEqual((event["tick"]-first["tick"]) & wire.MASK64, (k-1)*wire.TICK)
            result, args = consumer.update(event, frame)
            expected = ("waiting" if k < 8 else "discovering" if k == 8 else
                        "checking" if k in (9, 11, 12) else "live")
            wire.rays.verify(result, args, (expected,))
            if k < 10:
                self.assertFalse({"box", "pose", "facet"} & result.keys())
            if k < 8:
                self.assertIsNone(auto.job)
                self.retired(auto)
            elif k == 8:
                self.assertEqual(auto.pending.crcs, frozenset(f["crc32"] for _, f in events[:8]))
                self.assertEqual(auto.pending.stamp.session[-2:], (frame["generation"], event["view_gen"]))
                candidate, reason, _ = auto.job.result(timeout=12)
                self.assertIsNotNone(candidate, reason)
            elif k == 9:
                self.assertEqual(auto.votes, 1)
            elif k in (11, 12):
                pose = result.get("pose")
                self.assertIsNotNone(pose, "no motion observation")
                self.assertEqual((pose["frame"], pose["crc"]), (event["id"], frame["crc32"]))
                self.assertFalse(pose["metric_ready"])
                self.assertFalse({"dims", "volume_cm3", "rig_range_mm"} & pose.keys())
            else:
                self.assertEqual((result["initial"], result["support"]), (events[7][0]["id"], 2 if k==10 else 3))
                self.assertIsInstance(auto.live, track_session.Follow)
                self.assertEqual(auto.stamp.session[-2:], (frame["generation"], event["view_gen"]))
                self.assertEqual(auto.anchors, frozenset(f["crc32"] for _, f in events[:8]))

    def late_job(self, mode, calibration, new):
        # A fresh publisher restarts numbering. Make its first eight IDs AND
        # sensor timestamps collide exactly. The optical observations differ.
        first = new[0][0]
        _, prior, _ = receive(mode, 8, {}, first_id=first["id"], first_tick=first["tick"])
        for (a, f), (b, g) in zip(prior, new[:8], strict=True):
            self.assertEqual((a["id"], a["tick"]), (b["id"], b["tick"]))
            self.assertNotEqual(a["view_gen"], b["view_gen"])
            self.assertNotEqual(f["generation"], g["generation"])
            self.assertNotEqual(f["crc32"], g["crc32"])
        with closing(Consumer(*calibration)) as pipeline:
            auto = pipeline.auto
            held = Future()
            work = []
            submit = auto.pool.submit

            def delay_collection(*args, **kwargs):
                work.append(submit(*args, **kwargs))
                return held

            # Delay only collection, never fabricate a candidate or its votes.
            with patch.object(auto.pool, "submit", delay_collection):
                for entry in prior:
                    pipeline.update(*entry)
            self.assertIs(auto.job, held)
            value = work[0].result(timeout=12)
            self.assertIsNotNone(value[0], value[1])
            orphan = auto.pending
            # A busy consumer can miss the empty-ring event. The next frame
            # must independently retire the older segment via its lineage.
            pipeline.ring.clear()
            result, _ = pipeline.update(*new[0])
            self.assertEqual(result["state"], "discovering")
            self.assertIsNotNone(orphan.stop.requested)
            self.retired(auto)
            held.set_result(value)
            result, _ = pipeline.update(*new[1])
            self.assertEqual(result["state"], "waiting")
            self.assertFalse({"box", "pose", "facet"} & result.keys())
            self.retired(auto)
            self.assertIsNone(auto.pending)
            self.assertIsNone(auto.job)
            self.assertEqual((auto.stats["orphaned"], auto.reasons["old_segment"], auto.stats["seeds"]),
                             (1, 1, 0))

    def exercise(self, mode, n):
        # One missing datagram spoils each of n consecutive exposures.
        ordinals = (255, 256, wire.PACKETS[mode]-1, 0, 1)
        holes = {10+j:(ordinals[j],) for j in range(n)}
        calibration, events, report = receive(mode, 23+n, holes, move_at=20+n)
        expected = {"complete":23, "incomplete":n}
        if n >= 3:
            expected["capture_gap"] = 1
        self.assertEqual(report["counts"], expected)
        old, resets, new = events[:10], events[10:-13], events[-13:]
        self.assertEqual(len(resets), n+int(n >= 3))
        self.assertEqual([s["received"] for s in report["segments"]], [10, 13])
        with closing(Consumer(*calibration)) as consumer:
            self.segment(consumer, old)
            for event, frame in resets:
                self.assertEqual((event["event"], frame, event["ring"]), ("reset", None, 0))
                consumer.ring.clear()
                consumer.auto.reset()
                self.retired(consumer.auto)
            self.assertEqual(consumer.auto.stats["reset_live"], 1)
            self.assertNotEqual(old[-1][0]["view_gen"], new[0][0]["view_gen"])
            self.segment(consumer, new)
            self.assertEqual(consumer.auto.stats["published"], 3)
            self.assertEqual((new[9][0]["tick"]-old[-1][0]["tick"]) & wire.MASK64, (n+10)*wire.TICK)
            # Deliver the latest exposure twice, then an out-of-order older
            # one. Neither may count or resurrect the just withdrawn model.
            good = consumer.auto.stats["accepted_exposures"]
            for index in (-1, -2):
                result, _ = consumer.update(*new[index])
                self.assertEqual(result, dict(state="unavailable", reason="repeated_exposure"))
                self.assertEqual(consumer.auto.stats["accepted_exposures"], good)
                self.assertEqual(consumer.auto.stats["published"], 3)
                self.retired(consumer.auto)
        if n == 1:
            self.late_job(mode, calibration, new)
        print(f"{mode} synthetic loss={n} resets={len(resets)} first_new_to_box=9 intervals "
              f"last_good_to_box={n+10} intervals end_to_end_timing=False")

    def test_osr2_one(self): self.exercise("OSR2", 1)
    def test_osr2_two(self): self.exercise("OSR2", 2)
    def test_osr2_three(self): self.exercise("OSR2", 3)
    def test_osr2_five(self): self.exercise("OSR2", 5)
    def test_osr3_one(self): self.exercise("OSR3", 1)
    def test_osr3_two(self): self.exercise("OSR3", 2)
    def test_osr3_three(self): self.exercise("OSR3", 3)
    def test_osr3_five(self): self.exercise("OSR3", 5)


if __name__ == "__main__":
    unittest.main()
