"""Small synthetic-only control faults. No worker, camera or sockets."""
from dataclasses import replace
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fixture import TEST, w, np, pack, pattern
from geometry_v11.v20 import link
from geometry_v11.v20.lookahead import parallel as fast


def tag(i):
    return w.Frame(TEST, i+1, (i+1)*648000, -104, 864, 864, 100+i, 77,
                   93, 637000, 1.+i*.024, 1.02+i*.024, 0, None, None,
                   None, None, None)


class Ticket(unittest.TestCase):
    def setUp(self):
        self.tags = [tag(i) for i in range(8)]
        self.ticket = fast._stamp(self.tags, 1, 0, {"fx":1182.}, 0x3aca)

    def check_invalid(self, altered):
        with self.assertRaisesRegex(ValueError, "descriptor"):
            fast._stamp(altered, 1, 0, {"fx":1182.}, 0x3aca)

    def test_missing(self):
        self.check_invalid(self.tags[:7])

    def test_order(self):
        self.tags[3], self.tags[4] = self.tags[4], self.tags[3]
        self.check_invalid(self.tags)

    def test_duplicate(self):
        self.tags[4] = self.tags[3]
        self.check_invalid(self.tags)

    def test_segment(self):
        self.tags[4] = replace(self.tags[4], segment=3)
        self.check_invalid(self.tags)

    def test_clock(self):
        self.tags[4] = replace(self.tags[4], tick=self.tags[3].tick)
        self.check_invalid(self.tags)
        self.tags[4] = replace(tag(4), complete_s=.01)
        self.check_invalid(self.tags)

    def test_profile(self):
        for attr in ("session_id", "cfg_epoch", "calib_id", "swap"):
            new = replace(TEST, **{attr:True if attr=="swap" else 4321})
            self.tags[4] = replace(tag(4), profile=new)
            self.check_invalid(self.tags)

    def test_no_image_over_pipe(self):
        self.tags[3] = replace(tag(3), q=np.zeros(3))
        self.check_invalid(self.tags)

    def test_wrap(self):
        series = [replace(t, seq=(t.seq-4)&w.MASK32, tick=(t.tick-3*648000)&w.MASK64)
                  for t in self.tags]
        self.assertNotEqual(self.ticket, fast._stamp(series, 1, 0, {"fx":1182.}, 0x3aca))

    def test_unrelated_reply(self):
        altered = [replace(self.ticket, job=2), replace(self.ticket, epoch=3),
                   replace(self.ticket, evidence_crc=0),
                   replace(self.ticket, calibration=(("fx",1183.),))]
        for field in ("crc", "line_l", "line_r", "dt", "excluded", "commit_ticks"):
            tags = list(self.tags)
            tags[4] = replace(tags[4], **{field:1234})
            altered.append(fast._stamp(tags, 1, 0, {"fx":1182.}, 0x3aca))
        for ticket in altered:
            channel = SimpleNamespace(poll=lambda t: True,
                                      recv=lambda: ("branches", ticket, (), 0., 0.))
            with self.assertRaisesRegex(RuntimeError, "unrelated"):
                fast._receive(channel, self.ticket, {})

    def test_failed_worker(self):
        channel = SimpleNamespace(poll=lambda t: False)
        with self.assertRaises(TimeoutError):
            fast._receive(channel, self.ticket, {})
        channel = SimpleNamespace(poll=lambda t: True, recv=lambda: ("error", "fault"))
        with self.assertRaisesRegex(RuntimeError, "fault"):
            fast._receive(channel, self.ticket, {})

    def test_changed_storage(self):
        payload = np.arange(8*128, dtype="u1").reshape(8,128)
        tags = [replace(t, crc=w.crc32(a)) for t, a in zip(self.tags, payload)]
        fast._require_unchanged(tags, payload)
        payload[-1,-1] ^= 1
        with self.assertRaisesRegex(RuntimeError, "changed"):
            fast._require_unchanged(tags, payload)

    def test_shared_layout(self):
        data = bytearray(fast.DATA_SIZE)
        frames = tuple(range(8))
        mask = np.indices((w.HEIGHT,w.WIDTH), dtype="u2")[1]
        ref = SimpleNamespace(med=np.stack([mask+i for i in (0,5,7)]),
                              pool=np.stack([mask+i for i in (3,4,9)]).astype("u1"),
                              pairs=np.stack([mask%v==0 for v in (2,3,5)]),
                              eyes=tuple((mask+i).astype("u1") for i in (10,43)),
                              observed=(None, mask%7==0))
        fast._observations(data, frames, publish=ref)
        out = fast._observations(data, frames)
        for k in ("med", "pairs", "pool"):
            self.assertTrue(np.array_equal(getattr(ref,k), getattr(out,k)))
            self.assertFalse(getattr(out,k).flags.writeable)
        self.assertTrue(np.array_equal(ref.observed[1], out.observed[1]))
        self.assertTrue(np.shares_memory(out.observed[0], out.med))
        for a, b in zip(ref.eyes, out.eyes):
            self.assertTrue(np.array_equal(a,b))
            self.assertFalse(b.flags.writeable)
        self.assertEqual(out.items, (7,3,7))


class Association(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Identical pixels by construction, useful only for join/CRC tests.
        img = pattern(3)
        (quick,(qcrc,invalid,excluded,commit)), (raw,(crc,*_)) = (pack(img,k) for k in (False,True))
        cls.live, cls.still = [], []
        for full, payload, digest, target in (
                (False, quick, qcrc, cls.live), (True, raw, crc, cls.still)):
            q, conf, trusted, preview, pixels = w.unpack(payload, full)
            for i in range(8):
                f = replace(tag(i), crc=digest, invalid=invalid, excluded=excluded,
                            commit_ticks=commit, q=q, conf=conf, trusted=trusted,
                            preview=preview, pixels=pixels)
                if full:
                    f = replace(f, first_s=f.first_s+1., complete_s=f.complete_s+1.)
                target.append(f)

    def accepted(self, hist, live=None):
        j = link.Join(TEST)
        self.assertFalse(any(j.accept(f) for f in self.live if live is None or f.seq in live))
        return [out for f in hist if (out:=j.accept(f)) is not None]

    def test_no_invalid_group(self):
        self.assertEqual(len(self.accepted(self.still)),1)
        self.assertFalse(self.accepted(self.still[:7]))
        self.assertFalse(self.accepted(self.still, {1,2,3,5,6,7,8}))
        reordered = list(self.still)
        reordered[3], reordered[4] = reordered[4], reordered[3]
        self.assertFalse(self.accepted(reordered))
        self.assertFalse(self.accepted([*self.still[:3],*self.still[2:]]))

    def test_exposure_key(self):
        for change in (dict(line_l=865), dict(dt=104), dict(tick=100),
                       dict(complete_s=15.), dict(segment=3)):
            bad = list(self.still)
            bad[4] = replace(bad[4], **change)
            self.assertFalse(self.accepted(bad))

    def test_live_crc(self):
        bad = self.live[4]
        try:
            self.live[4] = replace(bad, crc=bad.crc ^ 1)
            self.assertFalse(self.accepted(self.still))
        finally:
            self.live[4] = bad

    def test_repeated_raw_eye_still_rejected(self):
        cam = dict(width=1280,height=720,baseline_mm=30.4,
                   fx=1100.,fy=1100.,cx=639.5,cy=359.5,d_cx=0.)
        result = fast.graph.candidates(tuple(f.pixels for f in self.still), cam)
        self.assertIsNone(result[0])
        self.assertEqual(result[1]["reason"], "repeated_eye")
        self.assertEqual(result[2], ())

    def test_worker_error_cuts_live_and_history(self):
        # No IPC needed to inject a failed future into the production poll.
        cam = dict(width=1280,height=720,baseline_mm=30.4,
                   fx=1100.,fy=1100.,cx=639.5,cy=359.5,d_cx=0.)
        station = object.__new__(fast.LookaheadStation)
        link.Station.__init__(station, TEST, cam, calibrated_id=TEST.calib_id, solver="panel")
        station._defer, station._pending, station._arm_fence = True, None, None
        station.last_joint = station.result = object()
        station.last_live_s = 10.
        station.task = Future()
        station.task.set_exception(RuntimeError("dropped_secondary"))
        try:
            with self.assertRaisesRegex(RuntimeError, "dropped_secondary"):
                station._poll()
            self.assertEqual(station.collect.segment, 1)
            self.assertIsNone(station.last_live_s)
            self.assertIsNone(station.last_joint)
            self.assertIsNone(station.task)
            self.assertIsNone(station.result)
            self.assertEqual(station.turn_state["reason"], "lookahead_failure")
        finally:
            station.close()

    def test_no_other_solver(self):
        for options in (dict(solver="original"), dict(solver="surface"), dict(defer_joint=False)):
            with self.assertRaisesRegex(ValueError, "deferred_panel_required"):
                fast.LookaheadStation(**options)


if __name__ == "__main__":
    unittest.main()
