"""An analytic session keeps evidence after close, never LIVE image buffers."""
from dataclasses import replace
from pathlib import Path
from time import perf_counter
import sys
import unittest
import weakref

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "turn_witness"))
from laboratory import decoded, Rig
from geometry_v11.v20.requested import Session


def start():
    rig = Rig(45)
    f = decoded(1, rig.frame(rig.angles[0]))
    instance = Session(f.profile, rig.cam, source="a"*64, grid_sha="b"*64, mode="extent",
                       confirmed=True, same_support=True, fixed=False, native_crc={}, live_crc={},
                       authorize=lambda n, i: None)
    t = perf_counter()
    frame = replace(f, first_s=t-.020, complete_s=t)
    refs = [(weakref.ref(x), x.nbytes) for x in (frame.q, frame.conf, frame.trusted, frame.preview)]
    state = instance.live(frame, None)
    if state[-1] != "no_current_measurement":
        instance.close()
        raise AssertionError(state)
    return instance, refs


class Close(unittest.TestCase):
    def test_report_after_close_releases_data(self):
        session, refs = start()
        self.addCleanup(session.close)
        before = session.timeline.snapshot()
        tracker = weakref.ref(session.track.tracker)
        self.assertGreaterEqual(sum(n for ref, n in refs if ref() is not None), 1280*720*4)
        session.close()
        for _ in range(2):
            session.close()
            result = {"source": {"stop": 0}}
            trace = {}
            session.append_evidence(result, trace)
            self.assertEqual(result["hands_free"]["session"], before)
            self.assertEqual(len(trace["track"]), 1)
            self.assertEqual(len(trace["observer"]), 1)
            self.assertFalse(result["hands_free"]["authorized"])
        self.assertEqual(sum(n for ref, n in refs if ref() is not None), 0)
        self.assertIsNone(tracker())
        self.assertEqual(session.live(None, None), (False, False, False, "session_closed"))
        self.assertFalse(session.track.passed(1, perf_counter()+1))
        session.still(None, None)
        session.cut("late_packet")
        self.assertIsNone(session.failure)
        self.assertEqual(before, session.timeline.snapshot())

    def test_cut_is_preserved(self):
        session, refs = start()
        tracker = weakref.ref(session.track.tracker)
        session.cut("input_gap")
        session.close()
        self.assertEqual(session.failure, "input_gap")
        self.assertEqual(session.timeline.snapshot()["cut"], "input_gap")
        self.assertEqual(session.track.failure, "input_gap")
        self.assertFalse(any(ref() is not None for ref, n in refs))
        self.assertIsNone(tracker())


if __name__ == "__main__":
    unittest.main()
