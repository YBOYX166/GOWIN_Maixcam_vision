"""Replay a registered comparison through the real trigger.

All exposure packets and trigger times are synthetic. No saved images, grading,
network or FPGA access. Scene geometry isn't handed to the workstation.
"""
import json
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace as NS
from unittest import TestCase, main
from unittest.mock import patch
from zlib import crc32

V = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(V/"v19_verify"))
from test_precision_action import CAM, d, DTYPE
from precision_scenes import Scene, frames
from geometry_v11 import dashboard
from geometry_v11.studio import cadence, inspection
from geometry_v11.v20 import turn_compare as c
from geometry_v11.v20.turn_compare.station import CompareTrigger

d.cv2.setNumThreads(1)


def packets(angle, visit, distance=1000):
    scene = Scene(distance, "print", angle, "regular", 790033+visit)
    for i, pixels in enumerate(frames(scene), 101+84*visit):
        raw = pixels.tobytes()
        cert = dict(tick=i*642512, skew_lines=.05, line_l=1305, line_r=1306, loc_ok=True,
                    loc_error=False, found=False, max_q=0, sectors=[], global_alert=0,
                    commit_ms=1., excluded=0, invalid=0, alert_ms=1., location_ms=2.)
        views = d.np.frombuffer(raw, DTYPE).reshape(480, 640)
        yield dict(frame_id=i, seconds=i/42., width=640, height=480, cfg_epoch=99, calib_id=8,
                   generation=7, flags=0, certificate=cert, raw=raw, crc32=crc32(raw),
                   **{k:views[k] for k in views.dtype.names})


def owner():
    def verify(f):
        d.require(f["cfg_epoch"] == 99 and f["calib_id"] == 8 and
                  crc32(f["raw"]) == f["crc32"], "invalid_frame")
    geom = NS(wire=NS(epoch=99), capture_class=42, cam=CAM, identity=verify)
    return NS(geom=geom, _registered=True, fault=None,
              auto=NS(refinement="refine", temporal_guard=True, open_faces=True),
              rx=NS(read=lambda now: (5, (), None, None), closed=False))


def exposure(desk, series, batch):
    # Dispatch synchronously to keep simulated exposure time independent of
    # host scheduling. This checks the same mode, token, report and keep API.
    with patch("geometry_v11.studio.exposure_trigger.threading.Thread"):
        request = desk.start("compare", series)["request"]
    report, first, ref = desk._evaluate("compare", 5, batch, request)
    d.require(first is ref is None, "no_reference")
    d.require(report["mode"] == "measure" and report["outcome"] == "solid",
              ("primary", report.get("evidence", {}).get("combined")))
    desk.report = inspection.Timed((report, batch[-1]["raw"]), perf_counter()+180.)
    desk.state.update(phase="ready")
    desk.stream.rx.read = lambda now: (5, [dict(batch[-1], seconds=now)], None, None)
    try:
        check_token(desk, request)
        receipt = desk.keep(request, series)
        return json.loads(dashboard.encode(receipt))
    finally:
        desk.stream.rx.read = lambda now: (5, (), None, None)


def check_token(desk, request):
    try:
        desk.keep(request, "invalid")
    except ValueError as exc:
        d.require(str(exc) == "expired_series", "different_failure")
    else:
        raise AssertionError("unbound token accepted")


def turn(first=32, distance=1000):
    desk = CompareTrigger(owner())
    rows, angle, token = [], first, "aimed"
    try:
        for i in range(3):
            record = exposure(desk, token, list(packets(angle, i, distance)))
            r = record["turn_comparison"]
            d.require(record["feedback"] and record["total"] == r["count"] == i+1 and
                      r["frames"] == record["frames"] and record["repeat_only"] and
                      not record["accuracy_verified"] and not r["accuracy_verified"] and
                      not r["metric_authorized"] and r["diagnostic_only"], "authority")
            rows.append(dict(angle=angle, meaning=r["kind"], time_ms=r.get("work_ms"),
                             base=record["mm"][-1]))
            if i < 2:
                d.require(desk.stream.turn_scope[0] == 5 and
                          desk.stream.turn_scope[1] <= desk.series.until, "scope")
                token = record["next"]
                angle += desk.series.target.turn
        d.require(desk._context is desk._pending is desk.series is desk.stream.turn_scope is None,
                  "retained_after_finish")
        return rows, record["summary"], r
    finally:
        desk.close()


class Station(TestCase):
    def test_exposure_order_and_content(self):
        batch = list(packets(32, 0))
        geom = owner().geom
        report = {"frames":[cadence.stamp(f, geom) for f in batch]}
        data = c.pixels(batch, report, geom)
        self.assertTrue(all(not p.flags.writeable for p in data))
        for bad in (batch[::-1], batch[1:], [dict(batch[0], raw=batch[1]["raw"]), *batch[1:]]):
            with self.assertRaises(ValueError):
                c.pixels(bad, report, geom)

    def test_do_not_take_identity_from_browser(self):
        station = CompareTrigger(owner())
        self.addCleanup(station.close)
        for wrong in (None, "start", "guided", "unissued", "假回执"):
            with self.assertRaisesRegex(ValueError, "expired_series"):
                station.start("compare", wrong)
        station.stream.geom.capture_class = 30
        with self.assertRaisesRegex(ValueError, "compare_live_only"):
            station.start("compare", "aimed")

    def test_stop_and_reacquire(self):
        from geometry_v11.studio.stream import Stream
        from geometry_v11.v20.turn_compare.station import Context
        desk = CompareTrigger(owner())
        self.addCleanup(desk.close)
        until = perf_counter()+10.
        desk._context = Context("current", (), until, 1)
        pipe = desk.stream
        pipe.auto.compact = False
        pipe.turn_scope = (5, until)
        pipe.auto.update = lambda *args: pipe.auto.compact

        def update(generation=5):
            return Stream._automatic(pipe, [], {"rx_generation": generation}, ())

        self.assertFalse(update(4))
        self.assertTrue(update())
        self.assertFalse(pipe.auto.compact)
        pipe.turn_scope = (5, perf_counter()-1.)
        self.assertFalse(update())
        pipe.turn_scope = (5, until)
        with self.assertRaisesRegex(ValueError, "expired_series"):
            desk.start("compare-stop", "not-mine")
        self.assertTrue(update())
        self.assertEqual(desk.start("compare-stop", "current"), {"stopped": True})
        self.assertFalse(update())
        self.assertIsNone(desk._context)

    def test_resume_only_the_same_exposure_and_build(self):
        from tempfile import TemporaryDirectory
        import e97_station as dev
        raw = tuple(d.np.frombuffer(f["raw"], DTYPE).reshape(480,640)
                    for f in packets(32, 0))
        with TemporaryDirectory() as root, patch.object(dev.d, "ROOT", Path(root).resolve()):
            folder = dev.path("00").parent / "parts"
            folder.mkdir(parents=True)
            path = folder/"00.json"
            item, linked, hit = dev.cached(path, 7, raw, CAM, "fixed")
            self.assertFalse(hit)
            self.assertIsNotNone(linked)
            self.assertLess(path.stat().st_size, 16384)
            with patch.object(dev, "_compute", side_effect=AssertionError("full recompute")):
                copy, restored, hit = dev.cached(path, 7, raw, CAM, "fixed")
                self.assertTrue(hit)
                self.assertEqual(dev._plain(item), dev._plain(copy))
                self.assertEqual(linked[2].binding, restored[2].binding)
                for uid, inputs, group in [(8,"fixed",raw), (7,"new",raw), (7,"fixed",raw[::-1])]:
                    with self.assertRaisesRegex(ValueError, "stale_cache"):
                        dev.cached(path, uid, group, CAM, inputs)
                record = json.loads(path.read_bytes())
                record["item"]["mark"] = "refused"
                path.write_bytes(dev._plain(record))
                with self.assertRaisesRegex(ValueError, "stale_cache"):
                    dev.cached(path, 7, raw, CAM, "fixed")

    def test_guided_session(self):
        from geometry_v11.v20.reentry import stationary
        with patch.object(stationary, "_search", wraps=stationary._search) as searches:
            rows, summary, result = turn()
            self.assertEqual(searches.call_count, 3)
        self.assertTrue(summary["ok"])
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[0]["meaning"], "collecting")
        self.assertEqual(rows[1]["meaning"], "collecting")
        self.assertTrue(all(0 < r["angle"] < 90 for r in rows))
        self.assertTrue(summary["show_model"])
        self.assertEqual(result["kind"], "compared")
        self.assertEqual(result["method"], "median")
        self.assertEqual(result["mm"], summary["median_mm"])
        self.assertAlmostEqual(result["volume_cm3"], summary["median_volume_cm3"])
        self.assertAlmostEqual(result["shift_px"], result["view_shift_px"][2])
        self.assertLessEqual(max(result["view_shift_px"]), 4.)
        self.assertEqual(result["links"], 3)
        self.assertTrue(d.np.allclose(result["mm"], [315., 137., 166.], rtol=.01))

    def test_recover_missing_side_at_steep_angle(self):
        from geometry_v11.v20.reentry import stationary
        batch = tuple(packets(71, 1))
        raw = tuple(d.np.frombuffer(f["raw"], DTYPE).reshape(480, 640) for f in batch)
        original, old = stationary.reconstruct(raw, CAM)
        self.assertIsNone(original)
        self.assertEqual(old["combined"], "missing_views")
        new, report = stationary.reconstruct(raw, CAM, compact=True)
        self.assertEqual(report["source"], "measured_compact")
        self.assertEqual(report["visibility"], "checked")
        self.assertTrue(d.np.allclose(new["dims"], [315., 137., 166.], rtol=.01))


if __name__ == "__main__":
    if sys.argv[1:] == ["--show"]:
        rows, summary, result = turn()
        print(json.dumps(dict(simulated=True, observations=rows,
                              median=summary["median_mm"], secondary=result)))
    else:
        main()
