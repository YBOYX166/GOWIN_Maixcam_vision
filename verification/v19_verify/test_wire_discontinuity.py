"""Bounded native parser and shared-memory tests, with synthetic E99 data only."""
import json
import unittest

import wire_discontinuity as wire


class WireDiscontinuity(unittest.TestCase):
    def replay(self, mode, total, plan, **kwargs):
        observed = []

        def watch(entry, view, geom, grid):
            self.assertFalse(view.closed)
            self.assertEqual(view.gen, entry["view_gen"])
            self.assertEqual(geom.capture_class, 42)
            self.assertEqual(geom.wire.epoch, 99)
            self.assertEqual(len(grid), 41*31*8)
            if entry["event"] == "reset":
                self.assertFalse(view.ring)
                self.assertIsNone(view.previous)
                self.assertFalse(view.times or view.hw)
            else:
                self.assertEqual(view.ring[-1]["frame_id"], entry["id"])
                self.assertEqual(view.ring[-1]["generation"], entry["decoder_gen"])
                self.assertEqual(view.ring[-1]["certificate"]["tick"], entry["tick"])
                self.assertGreaterEqual(entry["at_ms"], entry["received_ms"])
            observed.append(entry)

        report = wire.run(mode, total, plan, observe=watch, **kwargs)
        self.assertEqual(observed, report["trace"])
        self.assertTrue(report["closed"] and report["synthetic"])
        self.assertFalse(report["hardware"] or report["socket"] or report["model_measured"])
        self.assertEqual(report["clean_control"], total)
        self.assertEqual(report["relay"]["frames"], total-len(plan))
        self.assertEqual(report["relay"]["omitted"], 0)
        self.assertEqual(report["relay"]["peak"], int(len(plan) < total))
        self.assertEqual(report["shutdown_gen"], (observed[-1]["view_gen"] if observed else 0)+1)
        self.assertEqual(report["omitted_packets"] + report["received_packets"],
                         total*wire.PACKETS[mode])
        self.assertEqual(json.loads(json.dumps(report, allow_nan=False)), report)
        return report

    def test_first_last_and_batch_edges(self):
        for mode, size in wire.PACKETS.items():
            with self.subTest(mode=mode):
                plan = {i*2+1: (k,) for i,k in enumerate((0,255,256,size-2,size-1))}
                r = self.replay(mode, 12, plan)
                self.assertEqual(r["counts"], {"complete": 7, "incomplete": 5})
                self.assertEqual(r["fragment_gaps"]["missing_tail"], 1)
                self.assertEqual(r["fragment_gaps"]["missing_packets"], 5)
                self.assertEqual(r["fragment_gaps"]["interior"], 5)
                self.assertEqual(r["mixed_batches"], [])
                self.assertGreater(r["fast_packets"], size*11)
                self.assertEqual([e["received"] for e in r["segments"]], [1]*5+[2])
                events = r["trace"]
                self.assertEqual((events[0]["event"], events[0]["id"]), ("frame",1))
                for n in range(1,6):
                    a,b = events[n*2-1:n*2+1]
                    self.assertEqual((a["event"],a["at"],a["trigger"]), ("reset","open",2*n))
                    self.assertEqual((b["event"],b["at"],b["trigger"]), ("frame","finish",2*n))
                    self.assertEqual((a["ring"],b["ring"]), (0,1))
                    self.assertEqual((a["view_gen"],b["view_gen"]), (n+1,n+1))
                    self.assertEqual((a["source_gen"],b["source_gen"],b["decoder_gen"]), (n,n,n))
                    self.assertLess(a["batch_number"], b["batch_number"])

    def test_repeated_erasure_wrap_and_double_reset(self):
        for mode, size in wire.PACKETS.items():
            with self.subTest(mode=mode):
                r = self.replay(mode, 15, {2:(255,),3:(256,),4:(size-1,)}, boundary="mixed",
                                first_id=(1<<32)-5, first_tick=(1<<64)-5*wire.TICK)
                self.assertEqual(r["counts"], {"complete":12, "incomplete":3, "capture_gap":1})
                self.assertEqual(r["fragment_gaps"]["bursts"], 3)
                events = r["trace"]
                resets = [e for e in events if e["event"] == "reset"]
                self.assertEqual([(e["trigger"],e["at"]) for e in resets],
                                 [(3,"open"),(4,"open"),(5,"open"),(5,"finish")])
                self.assertEqual([e["batch_number"] for e in resets[:3]], r["mixed_batches"])
                self.assertEqual([e["view_gen"] for e in resets], [2,3,4,5])
                self.assertEqual(events[5]["batch_number"], events[6]["batch_number"])
                self.assertEqual([events[6][k] for k in ("event","id","tick","decoder_gen","view_gen","ring")],
                                 ["frame",0,0,4,5,1])
                segment = r["segments"][-1]
                self.assertEqual(segment["received"],10)
                for key,n in (("window8",7),("ten_fresh",9)):
                    self.assertEqual(segment[key]["id"], n)
                    self.assertAlmostEqual(segment[key]["tick_ms"], 1000*n*wire.PERIOD, places=3)
                    self.assertGreater(segment[key]["offline_ms"], 0)

    def test_endpoint_and_timeout(self):
        for mode, size in wire.PACKETS.items():
            for expire in (False,True):
                with self.subTest(mode=mode,expire=expire):
                    r = self.replay(mode, 3, {0:(0,),2:(size-1,)}, expire=expire)
                    self.assertEqual(r["fragment_gaps"], {"rollovers":1, "boundary":1})
                    self.assertEqual(r["pending_at_stop"], not expire)
                    expected = [("reset",1), ("frame",1)]
                    counts = {"complete":1,"incomplete":1}
                    if expire:
                        counts["timeout"] = 1
                        expected.append(("reset",2))
                        self.assertEqual(r["trace"][-1]["at"], "timeout")
                    self.assertEqual(r["counts"], counts)
                    self.assertEqual([(e["event"],e["trigger"]) for e in r["trace"]], expected)

    def test_missing_frame_vs_two_bursts(self):
        for mode, size in wire.PACKETS.items():
            with self.subTest(mode=mode):
                r = self.replay(mode, 5, {1:(),3:(0,1,size-2,size-1)}, batch=1)
                # Even a one-entry batch uses the C++ span when its ordinal
                # is expected. The three full inputs each have two scalar
                # records. The damaged input has only the first scalar row.
                self.assertEqual(r["fast_packets"], 3*(size-2)+size-5)
                self.assertEqual(r["counts"], {"complete":3,"missing":1,"incomplete":1})
                self.assertEqual(r["omitted_packets"], size+4)
                c = r["fragment_gaps"]
                self.assertEqual((c["missing_packets"], c["bursts"], c["missing_tail"]), (4,2,1))
                self.assertEqual([(e["event"],e["source_gen"]) for e in r["trace"]],
                                 [("frame",0),("reset",1),("frame",1),("reset",2),("frame",2)])

    def test_stop_with_no_complete_frame(self):
        for mode in wire.PACKETS:
            with self.subTest(mode=mode):
                r = self.replay(mode, 1, {0:(0,)})
                self.assertEqual(r["trace"], [])
                self.assertTrue(r["pending_at_stop"])
                self.assertEqual(r["counts"], {})
                self.assertEqual(r["shutdown_gen"], 1)

    def test_invalid_injection_refused(self):
        for plan in ({1:(-1,)},{1:(1280,)},{0:(3,3)},{2:(False,)},{3:(0,)}):
            with self.assertRaises(ValueError):
                wire.run("OSR2", 3, plan)
        for kwargs in (dict(batch=257),dict(batch=1,boundary="mixed"),dict(expire=True),
                       dict(first_id=1<<32),dict(first_tick=1<<64)):
            with self.assertRaises(ValueError):
                wire.run("OSR3", 2, {}, **kwargs)


if __name__ == "__main__":
    unittest.main()
