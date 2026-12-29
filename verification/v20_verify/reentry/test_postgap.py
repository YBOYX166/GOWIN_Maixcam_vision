"""Exercise the live OSR3 trigger with metadata only, no camera or worker thread."""
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from unittest import TestCase, main
from unittest.mock import patch
from zlib import crc32

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"v19_verify"))
import dev_roll  # Same verified OpenCV bootstrap as the selected workstation.
from geometry_v11.studio import exposure_trigger as trigger, cadence, inspection
from geometry_v11.v20.turn_compare.station import CompareTrigger


def snapshot(start, stop, *, rx=5, gen=7, rate=42, **counts):
    """Inclusive ID range. Receiver changes and decoder generation are independent."""
    frames = []
    for i in range(start, stop+1):
        raw = i.to_bytes(4, "little")
        cert = dict(tick=i*(642512 if rate == 42 else 900000))
        if rate == 42:
            cert.update(line_l=1305, line_r=1306)
        frames.append(dict(frame_id=i, seconds=(i-100)/rate, cfg_epoch=99, calib_id=8,
                           generation=gen, width=640, height=480, flags=0,
                           crc32=crc32(raw), raw=raw, certificate=cert))
    return rx, tuple(frames), rate, counts


class Feed:
    """Each read advances to its scripted receipt. Repeated polls cost virtual time."""
    closed = False
    now = 0.

    def __init__(self, steps):
        self.steps = iter(steps)
        self.last = None

    def perf_counter(self):
        return self.now

    def wait(self, delay):
        self.now += delay
        if self.now > 2.:
            raise AssertionError("unbounded acquisition")

    def read(self, now):
        self.last = next(self.steps, self.last)
        if self.last[1]:
            self.now = max(now, self.last[1][-1]["seconds"])
        return self.last


def inline(*, target, args, **kwargs):
    return NS(start=lambda: target(*args), join=lambda timeout: None)


class PostGap(TestCase):
    def setUp(self):
        self.click = snapshot(93, 100, complete=100)
        self.prefix = snapshot(95, 102, complete=102)
        self.empty = snapshot(1, 0, rx=6, complete=102, incomplete=1)
        self.fresh = snapshot(104, 111, rx=6, gen=8, complete=110, incomplete=1)

    def check(self, *steps, error=None, mode="measure", held=None, enabled=True,
              registered=True, timeout=.6, action=None):
        feed = Feed(steps)
        geom = NS(capture_class=steps[0][2], wire=NS(epoch=99))
        stream = NS(rx=feed, geom=geom, fault="", _registered=registered)
        desk = CompareTrigger(stream, timeout=timeout)
        self.addCleanup(desk.close)
        if enabled:
            desk.recover_loss = True
        if held == "first" or mode == "adjacent":
            desk.first = inspection.Timed(dict(token="front"), 10.)
        if held == "reference":
            desk.reference = inspection.Timed(object(), 10.)
        if held == "series":
            desk.series = NS(until=10.)
        calls = []

        def evaluate(mode, gen, frames, request):
            # Keep the production order gate, skip pixel decoding and solving.
            cadence.order(frames, geom)
            calls.append((gen, [f["frame_id"] for f in frames]))
            return dict(request=request, outcome="solid"), None, None

        desk._evaluate = evaluate
        desk.abort.wait = feed.wait
        if action:
            read = feed.read

            def intercept(now):
                row = read(now)
                if row is steps[-1]:
                    action(stream, feed)
                return row
            feed.read = intercept
        token = {"compare": "aimed", "adjacent": "front"}.get(mode)
        with patch.object(trigger, "threading", NS(Thread=inline)), \
             patch.object(trigger, "time", feed), patch.object(inspection, "time", feed):
            state = desk.start(mode, token)
            result, raw = desk.read(state["request"])
        if error:
            self.assertEqual((state["phase"], state.get("reason")), ("rejected", error), state)
            self.assertFalse(state["has_report"])
            self.assertIsNone(raw)
            self.assertEqual(calls, [])
            return state
        self.assertEqual(state["phase"], "ready", state)
        tail = steps[-1][1][-1]
        self.assertEqual(calls, [(steps[-1][0], list(range(tail["frame_id"]-7, tail["frame_id"]+1)))])
        self.assertIs(raw, tail["raw"])
        self.assertTrue(result["acquisition"]["post_trigger"])
        return result["acquisition"]

    def test_post_click_only_and_clean_start(self):
        end = snapshot(101, 108, complete=108)
        for initial in (self.click, snapshot(1, 0, complete=100)):
            with self.subTest(empty=not initial[1]):
                acq = self.check(initial, self.prefix, end)
                self.assertEqual(acq["reacquired"], 0)

    def test_initial_empty_ring_only_allows_accounted_loss(self):
        # The cumulative CRC history predates the click. Only *new* errors veto.
        initial = snapshot(1, 0, complete=100, crc=2)
        allowed = (dict(missing=1), dict(incomplete=1))
        for changes in (*allowed, dict(crc=3), dict(stale=1),
                        dict(missing=1, duplicate=1), dict(incomplete=1, crc=3)):
            counters = {"crc": 2, **changes}
            empty = snapshot(1, 0, rx=6, complete=100, **counters)
            final = snapshot(102, 109, rx=6, gen=8, complete=108, **counters)
            for gap in ((), (empty,)):
                with self.subTest(changes=changes, notified=bool(gap)):
                    if changes in allowed:
                        acq = self.check(initial, *gap, final)
                        self.assertEqual(acq["receiver_changes"], 1)
                    else:
                        self.check(initial, *gap, final, error="different_profile")

    def test_discard_prefix_with_or_without_empty_notification(self):
        growing = tuple(snapshot(104, i, rx=6, gen=8, complete=i-1, incomplete=1)
                        for i in range(104, 111))
        for gap in ((), (self.empty, self.empty), (self.empty, *growing)):
            with self.subTest(polls=len(gap)):
                acq = self.check(self.click, self.prefix, *gap, self.fresh)
                self.assertEqual((acq["receiver_changes"], acq["reacquired"]), (1, 1))

    def test_multiple_losses_and_long_capture_interval(self):
        partial = snapshot(104, 105, rx=6, gen=8, complete=104, incomplete=1)
        # Missing IDs 106..108 increment the decoder once, then once more
        # at completion of 109 because four OSR3 periods exceed 90 ms.
        last = snapshot(109, 116, rx=8, gen=10, complete=112,
                        incomplete=1, missing=3, capture_gap=1)
        acq = self.check(self.click, self.prefix, self.empty, partial, partial, last)
        self.assertEqual((acq["receiver_changes"], acq["reacquired"]), (2, 2))

    def test_host_drop_mixed_with_decoded_gap_is_a_veto(self):
        import threading
        source = Feed([self.click, self.prefix, self.fresh, self.fresh])
        source.gen = self.fresh[0]
        source.slow = 2
        source.epoch = (self.fresh[1][-1]["generation"], 3)
        source.lock = threading.Lock()
        # Reject a snapshot racing two older generations, bind the third
        # to the current counters, never mutate the decoder's own counts.
        state = trigger.counted_read(source, .1)
        self.assertEqual(state[:2], self.fresh[:2])
        self.assertEqual(state[3]["delivery_late"], 2)
        self.assertEqual(state[3]["relay_omitted"], 3)
        self.assertNotIn("relay_omitted", self.fresh[3])
        for field in ("relay_omitted", "delivery_late"):
            after = self.fresh[:3] + (dict(self.fresh[3], **{field: 1}),)
            self.check(self.click, self.prefix, after, error="different_profile")
        source.epoch = None
        with self.assertRaisesRegex(ValueError, "different_profile"):
            trigger.counted_read(source, .1)
        source.gen = 100
        with self.assertRaisesRegex(ValueError, "different_profile"):
            trigger.counted_read(source, .1)

    def test_seven_after_loss_never_borrow_one_or_extend_deadline(self):
        seven = snapshot(104, 110, rx=6, gen=8, complete=109, incomplete=1)
        state = self.check(self.click, self.prefix, self.empty, seven,
                           timeout=.35, error="capture_timeout")
        self.assertEqual(state["peak"], 7)
        self.assertTrue(350 <= state["elapsed_ms"] <= 359)

    def test_read_delayed_past_deadline(self):
        # Last frame arrived at 262 ms but the acquiring thread only gets the
        # snapshot at 280 ms. The original click budget ends at 270 ms.
        def delayed(stream, feed):
            feed.now = .280
        self.check(self.click, self.prefix, self.fresh, timeout=.270,
                   action=delayed, error="capture_timeout")

    def test_reject_decoder_faults_and_counter_inconsistency(self):
        for change in (dict(crc=1), dict(duplicate=1), dict(stale=1), dict(old=1),
                       dict(complete=109), dict(incomplete=0), dict(complete=1)):
            with self.subTest(change=change):
                row = (*self.fresh[:3], dict(self.fresh[3], **change))
                self.check(self.click, self.prefix, self.empty, row, error="different_profile")

    def test_reject_mixed_generation_replay_and_bad_clocks(self):
        for index, field, value, error in (
                (3, "generation", 7, "different_profile"),
                (0, "cfg_epoch", 98, "different_profile"),
                (-1, "calib_id", 9, "different_profile"),
                (0, "crc32", self.prefix[1][-1]["crc32"], "discontinuity"),
                (3, "frame_id", 106, "discontinuity"),
                (0, "tick", 0, "discontinuity"),
                (-1, "tick", 0, "discontinuity"),
                (0, "line_r", 1200, "camera_line_clock")):
            with self.subTest(index=index, field=field):
                row = snapshot(104, 111, rx=6, gen=8, complete=110, incomplete=1)
                target = row[1][index]
                if field in ("tick", "line_r"):
                    target = target["certificate"]
                target[field] = value
                self.check(self.click, self.prefix, row, error=error)

    def test_disconnect_rebind_or_profile_replacement(self):
        for attr, value, code in (("closed", True, "camera_offline"),
                                  ("rx", NS(closed=False), "different_profile"),
                                  ("geom", NS(capture_class=42, wire=NS(epoch=99)), "different_profile")):
            with self.subTest(attr=attr):
                def change(stream, feed):
                    setattr(feed if attr == "closed" else stream, attr, value)
                self.check(self.click, self.prefix, self.fresh, action=change, error=code)

    def test_other_modes_and_held_state_remain_strict(self):
        for options in (dict(mode="first"), dict(mode="adjacent"), dict(mode="reference"),
                        dict(mode="compare"), dict(held="first"), dict(held="reference"),
                        dict(held="series"), dict(enabled=False), dict(registered=False)):
            with self.subTest(options=options):
                self.check(self.click, self.prefix, self.fresh, error="different_profile", **options)
        self.check(snapshot(93, 100, rate=30, complete=100),
                   snapshot(102, 109, rate=30, rx=6, gen=8, complete=108, missing=1),
                   error="different_profile")


if __name__ == "__main__":
    main()
