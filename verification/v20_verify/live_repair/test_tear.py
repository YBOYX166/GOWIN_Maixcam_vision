"""Small CPU packet and bookkeeping checks. No native DLLs or solver runs.

The two tear.py modes separately exercise real native ingress, three
authorized synthetic histories, the solver, revocation and restart.
"""
from collections import Counter, deque
from dataclasses import replace
from types import SimpleNamespace
import unittest
from zlib import crc32

import tear
from packet_walk import Sender, repair, np, w
from triple_source import Carrier


class Local(tear.walk.ExpressDuplex):
    """Use the real _bind/expire/_cut policy with the reference decoder."""
    def __init__(self):
        self.live = repair.Decoder(tear.PROFILE)
        self.history = self.latest = self.failure = None
        self.staged = Counter()
        self._release = deque()


def stream(tx, seq, n=0):
    payload = np.empty((w.HEIGHT, w.WIDTH//2), w.PAIR)
    payload["words"].fill(0xa000 | (1200+seq))
    payload["display"].fill(seq)
    proof = crc32(payload), 0, 0
    tx.trailer(payload, tx.originals(seq, payload, proof))
    clean = Carrier(seq, tx.packets, b"", (*proof, 550123), (), None,
                    tuple(range(tear.TOTAL)), (), 0, 0, -1)
    return tear.erase(clean, n) if n else clean


def receive(d, c, now):
    missing = set(c.drops)
    result = []
    for i, row in enumerate(c.rows):
        if i not in missing:
            frame = d.live.push(row.tobytes(), tear.PROFILE.peer, now)
            if frame is not None:
                d._bind(frame)
                result.append(frame)
    return result


class PacketBoundary(unittest.TestCase):
    def test_exact_intervals_and_no_history_interleaving(self):
        c = stream(Sender(), 1)
        for n in (30, 31):
            damaged = tear.erase(c, n)
            self.assertEqual(damaged.drops, tuple(range(1770, 1770+n)))
            self.assertEqual(damaged.holes, tuple(range(1770, 1800)))
            self.assertEqual(bytes(c.rows[damaged.drops[-1], :4]), b"OLX1" if n == 31 else b"OSH4")
        for bad in (replace(c, generation=1), replace(c, control=b"OHA4"),
                    replace(c, drops=(1,)), replace(c, wire=(~0,)+c.wire)):
            with self.assertRaisesRegex(ValueError, "wrong_boundary_carrier"):
                tear.erase(bad, 31)

    def probe(self, mode):
        d = Local()
        cuts = []
        guard = tear.LossGuard(d, SimpleNamespace(cut=cuts.append))
        tx = Sender()
        # Explicit packet timestamps test the expiry predicate without sleeps.
        # The integration driver instead waits out both real deadlines.
        start = tear.clock()-1.
        good = stream(tx, 1, 30)
        live, = receive(d, good, start)
        self.assertEqual((live.crc, live.invalid, live.excluded, live.commit_ticks), good.proof)
        self.assertEqual(d.live.last_delivery.recovered, tear.HOLES)
        bad = stream(tx, 2, 31)
        late = tuple(bad.rows[i].tobytes() for i in (1799, 1800))
        self.assertFalse(receive(d, bad, start+.024))
        self.assertEqual((d.live.active, d.live.left), (2, 30))
        self.assertIsNone(d.live.last_delivery)
        self.assertIsNone(guard.after_batch())
        self.assertFalse(cuts)
        if mode == "next":
            following, = receive(d, stream(tx, 3), start+.048)
            self.assertEqual((following.seq, following.segment), (3, 1))
            event = guard.after_batch()
            reason = "discontinuous_live"
            self.assertEqual(d.live.counts["incomplete"], 1)
        else:
            event = guard.poll()
            reason = "live_timeout"
            self.assertEqual(d.live.counts["timeout"], 1)
        self.assertEqual(event.reason, reason)
        self.assertIs(guard.after_batch(), event)
        self.assertIs(guard.poll(), event)
        self.assertEqual(cuts, [reason])
        self.assertEqual(d.live.counts["aborted"], 1)
        self.assertEqual(d.live.counts["repaired_packets"], 30)
        tear.replay_stale(d.live, late)
        self.assertEqual(d.live.counts["live"], 1+int(mode == "next"))
        self.assertEqual(d.failure, reason)

    def test_next_exposure_causes_one_withdrawal(self):
        self.probe("next")

    def test_timeout_causes_one_withdrawal(self):
        self.probe("timeout")


def evidence(mode):
    next_frame = int(mode == "next")
    first = 403+next_frame
    last = first+tear.RESUMED-1
    reason = "discontinuous_live" if next_frame else "live_timeout"
    fault = dict(first_joint=400, repaired=401, absent=402, prior_permits=1,
                 last_dispatched=401, reason=reason, ttl_ms=120.,
                 last_valid_complete_s=1., first_missing_packet_s=1.024,
                 revocation=dict(observed_s=1.13, cut_s=1.131, reason=reason))
    post = dict(first=first, last=last, callbacks=tear.RESUMED, joint=0, shown=0,
                new_requests=0, late_rejected=2, origin_s=1.2, first_callback_s=1.224)
    return dict(mode=mode, fault=fault, resumed=post, synthetic=True, authorized=False,
                device=False, socket=False, automatic_reconnect=False, history_verified=24,
                packets=last*tear.TOTAL+3*tear.walk.HISTORY-61,
                decoder=dict(live=last-1, aborted=1, repaired_frames=1, repaired_packets=30,
                             incomplete=next_frame, timeout=1-next_frame))


class Boundaries(unittest.TestCase):
    def test_rejection_cannot_count_as_a_delivery(self):
        for mode in ("next", "timeout"):
            report = evidence(mode)
            self.assertTrue(tear.check(report)["revoked"])
            report["decoder"]["live"] += 1
            with self.assertRaisesRegex(ValueError, "unexplained_loss"):
                tear.check(report)

    def test_too_early_or_stale(self):
        for key in ("new_requests", "joint", "shown", "first", "late_rejected"):
            report = evidence("next")
            report["resumed"][key] += 1
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "failed_restart"):
                tear.check(report)
        report = evidence("timeout")
        report["fault"]["revocation"]["observed_s"] = 1.05
        with self.assertRaisesRegex(ValueError, "early_timeout"):
            tear.check(report)
        report = evidence("next")
        report["fault"]["prior_permits"] = 0
        with self.assertRaisesRegex(ValueError, "unproven_cut"):
            tear.check(report)


if __name__ == "__main__":
    unittest.main()
