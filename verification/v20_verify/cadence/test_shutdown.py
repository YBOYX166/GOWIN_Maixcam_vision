"""Two partial full-resolution buffers, but no sockets, DLL builds or pictures."""
import socket
import sys
import unittest
import weakref
from contextlib import ExitStack
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "software/host_pc"))
from geometry_v11.v20.cadence import stream as m
from geometry_v11.v20 import wire as w

PROFILE = w.Profile(0x06000001, 1, 0x2520abba, True, ("127.0.0.1", 6160))
LOCAL = SimpleNamespace(family=socket.AF_INET, type=socket.SOCK_DGRAM,
                        gettimeout=lambda: None, getsockname=lambda: ("127.0.0.1", 6160))


class Incomplete:
    def __init__(self, binding):
        self.live = w.Decoder(binding)
        self.still = w.Decoder(binding)
        for k, (dec, count) in enumerate(((self.live, w.LIVE), (self.still, w.STILL))):
            assert dec._start(23+k, count, (50+k,), 1.)
            dec.counts["duplicate"] = 2+k
        self.size = sum(len(d.data)+len(d.seen) for d in (self.live, self.still))


class Shutdown(unittest.TestCase):
    def run_case(self, why):
        with ExitStack() as stack:
            stop = Event()
            if why != "queue_overrun":
                stop.set()
            closed = []

            def close():
                closed.append(True)
                if why == "close_error":
                    raise RuntimeError(why)
                return 12

            fake = SimpleNamespace(stats={"queued":7}, close=close, read=lambda buf: -10055)
            stack.enter_context(patch.object(m.link, "Duplex", Incomplete))
            stack.enter_context(patch.object(m.queued_reader, "library", lambda *a: None))
            stack.enter_context(patch.object(m.queued_reader, "Session", lambda *a: fake))
            s = m.LiveStream.preview(PROFILE)
            self.assertEqual(s._dec.size, 8762040)
            self.assertIsNone(s.final_counts())
            ref = weakref.ref(s._dec)
            if why == "stopped":
                out = s.run(LOCAL, stop)
                self.assertEqual(out, s.final_counts())
                out["live"].clear()
            else:
                problem = OSError if why == "queue_overrun" else RuntimeError
                with self.assertRaisesRegex(problem, why):
                    s.run(LOCAL, stop)
            self.assertEqual(closed, [True])
            self.assertIsNone(ref())
            state, raw = s.snapshot()
            self.assertEqual(raw, b"")
            self.assertFalse(state["available"])
            self.assertFalse(state["model"]["compatible"])
            event = "queue_overrun" if why == "queue_overrun" else "stopped"
            self.assertEqual(state["state"], event)
            counts = s.final_counts()
            self.assertEqual(counts["events"][event], 1)
            self.assertEqual(counts["live"]["duplicate"], 2)
            self.assertEqual(counts["still"]["duplicate"], 3)
            self.assertEqual(counts["native"], None if why=="close_error" else dict(peak=12, queued=7))
            counts["events"].clear()
            self.assertEqual(s.final_counts()["events"][event], 1)
            with self.assertRaisesRegex(RuntimeError, "new_stream_required"):
                s.run(LOCAL, stop)

    def test_stop(self):
        self.run_case("stopped")

    def test_overrun(self):
        self.run_case("queue_overrun")

    def test_cleanup_failure(self):
        self.run_case("close_error")


if __name__ == "__main__":
    unittest.main()
