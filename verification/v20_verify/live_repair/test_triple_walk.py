"""Receipt and lineage checks independent of the local decoder DLLs."""
import copy
import json
from types import SimpleNamespace
import unittest

import triple_walk as path
from one_ahead import SEED
from mixed import HISTORY


def receipt():
    direct = dict(**path.EMPTY, seed=SEED, mode="turn", grid="first-grid",
                  branch="direct", commands=[(1,27),(2,147),(3,271)], joins=[8]*3,
                  deliveries=576, tracked=576, status_counts={"checked":576}, motion_error=None,
                  queue=2, solved_late=False, retired=[114,235,563], stationary=[True]*3,
                  visit_reason=["ok"]*3, observed_by=[152,274,452], ready_by=[151,274,451],
                  decision="ok", eligibility=[True]*3, continuity="consistent_visible_motion_only",
                  longest_joint=65, joint=100, first_joint=452, last_joint=562, vetoes=None,
                  live_digest="live", history_digest="history", plan="geometry", native_sha256="a"*64,
                  mean=41.62, minimum_counts=[40,206,414])
    history = 3*HISTORY
    sent = 576*1830+history-8064-15-4
    receiver = dict(begun=3, sealed=3, verified=3, ohx_datagrams=history-15)
    inputs = dict(data_sent=sent, controls=6, checked_live=576, lost_original=8064,
                  lost_history=15, lost_parity=4, ohx1=history)
    expected = [n for _, i in direct["commands"] for n in range(i+4, i+12)]
    src = dict(grid_sha=direct["grid"], fault="burst", carriers=576, counts=inputs, queued_slots=0,
               peak_slots=8, commands=direct["commands"], inspected=expected, captures=24,
               live_digest="live", history_digest="history", native_sha256="a"*64, released_sha256="a"*64,
               missing_ohx1=[[g, i+4, k*33] for g,i in direct["commands"] for k in range(5)])
    io = dict(receiver=receiver, decoder=dict(live=576, repaired_packets=8064, repaired_frames=576), slots=24,
              joined_live=24, mixed_batches=12, controls=6, data_packets=sent,
              history_stats=[{"recovered":5} for _ in range(3)])
    return direct, dict(copy.deepcopy(direct), branch="burst", source=src, ingress=io)


def rejected():
    sent = 121*1830+15838
    counts = dict(data_sent=sent, controls=2, checked_live=121, ohx1=15840,
                  lost_original=0, lost_parity=0, lost_history=2)
    source = dict(fault="double", commands=[(1, 27)], captures=8, carriers=121, inspected=[],
                  queued_slots=0, counts=counts, missing_ohx1=[[1, 31, 0], [1, 31, 1]])
    ingress = dict(controls=2, frames=121, data_packets=sent, decoder=dict(live=121),
                   receiver=dict(ohx_datagrams=15838, begun=1, rejected=1),
                   history_stats=[{}], missing_ohx1=[[1, 31, 0], [1, 31, 1]])
    return dict(**path.EMPTY, mode="turn", error="incomplete", commands=[(1,27)],
                branch="double", joint=0, released=0, rejected_at=121, source=source, ingress=ingress)


class Guard(unittest.TestCase):
    def test_scope_and_callback_threshold(self):
        ref, result = receipt()
        self.assertTrue(path.check("held", result, json.loads(json.dumps(ref)))["callback_rate"])
        for mins in ([39,200,400], [40,199,400], [40,200,399]):
            result["minimum_counts"] = mins
            flags = path.check("held", result, ref)
            self.assertTrue(flags["structure"])
            self.assertFalse(flags["callback_rate"])
        with self.assertRaisesRegex(ValueError, "scope"):
            path.check("held", dict(result, authorized=True), ref)

    def test_changed_pixels_and_geometry(self):
        ref, result = receipt()
        for k in ("live_digest", "history_digest", "grid", "plan"):
            with self.subTest(k=k), self.assertRaisesRegex(ValueError, "different_"+k):
                path.check("held", result, dict(ref, **{k:"second"}))
        with self.assertRaisesRegex(ValueError, "need_direct"):
            path.check("held", result)
        with self.assertRaisesRegex(ValueError, "need_direct"):
            path.check("held", result, result)
        with self.assertRaisesRegex(ValueError, "different_native_sha256"):
            path.check("held", result, dict(ref, native_sha256="b"*64))
        without_digest = dict(ref)
        del without_digest["native_sha256"]
        with self.assertRaisesRegex(ValueError, "missing_native_digest"):
            path.check("held", without_digest)
        result["source"]["released_sha256"] = "different"
        with self.assertRaisesRegex(ValueError, "silent_corruption"):
            path.check("held", result, ref)

    def test_no_hidden_missing_frames(self):
        for parent, name in (("counts","checked_live"), ("receiver","sealed"),
                             ("decoder","live"), ("decoder","repaired_frames"),
                             ("decoder","repaired_packets")):
            ref, result = receipt()
            group = result["source" if parent == "counts" else "ingress"][parent]
            group[name] -= 1
            with self.subTest(counter=name), self.assertRaises(ValueError):
                path.check("held", result, ref)

    def test_same_counts_different_exposure(self):
        ref, result = receipt()
        result["source"]["inspected"][-1] += 1
        with self.assertRaisesRegex(ValueError, "silent_corruption"):
            path.check("held", result, ref)

    def test_mismatched_damage(self):
        ref, result = receipt()
        result["ingress"]["history_stats"][1]["recovered"] -= 1
        with self.assertRaisesRegex(ValueError, "missing_erasure_experiment"):
            path.check("held", result, ref)
        result["source"]["fault"] = result["branch"] = "clean"
        with self.assertRaisesRegex(ValueError, "not_clean"):
            path.check("held", result, ref)

    def test_rejection_has_no_release(self):
        result = rejected()
        self.assertTrue(path.check("held", result)["rejected"])
        with self.assertRaisesRegex(ValueError, "wrong_cut"):
            path.check("held", dict(result, released=1))
        for key, value in (("frames", 120), ("controls", 1), ("data_packets", 121*1830),
                           ("missing_ohx1", [[1, 31, 0], [1, 31, 33]])):
            changed = dict(result, ingress=dict(result["ingress"], **{key: value}))
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "wrong_double_loss"):
                path.check("held", changed)
        with self.assertRaisesRegex(ValueError, "wrong_double_loss"):
            path.check("held", dict(result, rejected_at=120))

    def test_per_visit_recovery_and_clean_control(self):
        ref, result = receipt()
        io, src = result["ingress"], result["source"]
        io["history_stats"] = [dict(recovered=x) for x in (4, 6, 5)]
        with self.assertRaisesRegex(ValueError, "missing_erasure_experiment"):
            path.check("held", result, ref)
        src["fault"] = result["branch"] = "clean"
        src["missing_ohx1"] = []
        io["data_packets"] = 576*1830+3*HISTORY
        src["counts"].update(lost_original=0, lost_history=0, lost_parity=0,
                             data_sent=io["data_packets"])
        io["receiver"]["ohx_datagrams"] = 3*HISTORY
        io["decoder"] = dict(live=576)
        io["history_stats"] = [{}, dict(redundant=6), {}]
        self.assertTrue(path.check("held", result, ref)["structure"])
        for key in ("erasure", "other_generation", "foreign", "recovered"):
            io["history_stats"][2] = {key: 1}
            with self.subTest(key=key), self.assertRaises(ValueError):
                path.check("held", result, ref)

    def test_batch_boundary_and_source_lateness(self):
        for n, last in ((1830, None), (2022, 1919), (1926, 959), (2001, 1791)):
            positions = [] if last is None else [last]
            runs = list(path.cuts(n, positions))
            self.assertEqual([i for a, b in runs for i in range(a, b)], list(range(n)))
            self.assertTrue(all(0 < b-a <= path.native.BATCH for a,b in runs))
            self.assertLessEqual(len(runs), (n+path.native.BATCH-1)//path.native.BATCH+1)
            if last is not None:
                self.assertIn(last+1, [a for a, _ in runs])
        rows = [SimpleNamespace(due=0., callback=.119), SimpleNamespace(due=.5, callback=.625)]
        self.assertEqual(path.slot_delays(rows),
                         dict(callback_120_ms_past_slot=1, max_slot_to_callback_ms=125.))

    def test_double_loss_uses_bytes_at_ingress(self):
        probe = path.MissingHistory()
        # All other words were observed. Only two example rows need storage.
        probe.seen[:] = True
        probe.seen[0, :4] = False
        buf = path.np.zeros((5, path.w.LENGTH), dtype="u1")
        for pos, ordinal in ((0, 3), (4, 2)):
            buf[pos, 4:12] = path.np.frombuffer(
                bytes.fromhex("0000001f") + ordinal.to_bytes(2, "big") + bytes.fromhex("07bc"), "u1")
        probe.record(buf, path.np.array([0, 4]), 31)
        self.assertEqual(probe.missing(31), [[1, 31, 0], [1, 31, 1]])
        with self.assertRaisesRegex(ValueError, "history_header"):
            probe.record(buf, path.np.array([0, 4]), 32)


if __name__ == "__main__":
    unittest.main()
