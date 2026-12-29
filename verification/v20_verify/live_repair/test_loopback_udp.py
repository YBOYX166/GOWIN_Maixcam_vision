"""Offline tests. These never open sockets, load local sender DLLs or compile."""
import ctypes as ct
from hashlib import sha256
import unittest
from zlib import crc32

from loopback_source import (FULL, HOST, MAXIMUM, REPLAY, SERVICE, SHORT, STATUS, STEP,
                             TOTAL, Span, np, plan, positions, update_digest, validate, w)
from loopback_udp import CELL, description, digest_batch, native, run


class Plan(unittest.TestCase):
    def test_no_implicit_udp_and_exact_loopback(self):
        with self.assertRaisesRegex(ValueError, "explicit_run_required"):
            run()
        a, b = (HOST, 51201), (HOST, 51202)
        validate(a, b)
        for bad in (("0.0.0.0", 51202), ("127.0.0.2", 51202), ("192.0.2.1", 51202),
                    ("localhost", 51202), (HOST, 0), (HOST, 65536), a):
            for endpoints in ((a, bad), (bad, a)):
                with self.assertRaisesRegex(ValueError, "loopback_only"):
                    validate(*endpoints)
        self.assertEqual(ct.sizeof(Span), 48)
        self.assertEqual(CELL.itemsize, native.STRIDE)
        self.assertLess(MAXIMUM*SERVICE, STEP)
        self.assertAlmostEqual(1./STEP, 94_400_000/(3024*750))

    def test_bounded_counts_and_synthetic_commands(self):
        for full, periods, stopped, clean_total, lost in (
                (False, 23, SHORT, 44780, 182), (True, 104, STATUS, 206162, 212)):
            clean = description(full, True)
            impaired = description(full, False)
            self.assertEqual(clean["carriers"], periods)
            self.assertEqual(clean["planned_datagrams"], clean_total)
            self.assertEqual(impaired["planned_datagrams"], clean_total-lost)
            self.assertEqual(impaired["crc_flips"], 2)
            self.assertEqual(impaired["expected_release"], 8 if full else 0)
            self.assertFalse(impaired["device"] or impaired["authorized"])
            commands = []
            for seq in range(1, periods+1):
                rows, drops, flips, cmd = plan(seq, full, False)
                self.assertTrue(len(rows) <= MAXIMUM)
                self.assertEqual(list(drops), sorted(set(drops)))
                self.assertTrue(set(drops).isdisjoint(flips))
                if cmd:
                    self.assertEqual((cmd[:4], len(cmd)), (b"OHA4", 44))
                    self.assertEqual(crc32(cmd[:-4]), int.from_bytes(cmd[-4:], "big"))
                    self.assertEqual(int.from_bytes(cmd[32:36], "big"), seq)
                    commands.append((seq, cmd[4]))
            self.assertEqual(commands, [(1, 3), (stopped, 0)])
            for seq in (0, periods+1):
                with self.assertRaisesRegex(ValueError, "source_limit"):
                    plan(seq, full, False)

    def test_span_copy_and_loss_digest(self):
        for seq in (1, REPLAY, REPLAY+1, REPLAY+2, REPLAY+3, REPLAY+4,
                    REPLAY+8, REPLAY+10, STATUS, FULL):
            wire, drops, _, _ = plan(seq, True, False)
            spans, history = positions(wire)
            indices = [None]*len(wire)
            for a, b, base in spans:
                indices[a:b] = range(base, base+b-a)
            for seqno, pos in enumerate(history):
                indices[pos] = ~seqno
            self.assertEqual(tuple(indices), wire)
            self.assertEqual(len(indices)-len(history), TOTAL)
            rows = np.asarray(indices, dtype="<i4").reshape(-1, 1)
            digest = sha256()
            update_digest(digest, rows, drops)
            reference = sha256()
            for pos, row in enumerate(rows):
                if pos not in drops:
                    reference.update(row)
            self.assertEqual(digest.digest(), reference.digest())


class NativeRead(unittest.TestCase):
    def test_wire_digest_preserves_control_placement_and_ignores_padding(self):
        cells = np.zeros(9, CELL)
        cells["size"] = [44, w.LENGTH, w.LENGTH, 44, 44, w.LENGTH, 44, w.LENGTH, 44]
        cells["peer"] = 1
        cells["data"] = np.arange(9, dtype="u1")[:, None]
        scratch = np.empty((9, w.LENGTH), np.uint8)
        expected = sha256()
        for cell in cells:
            expected.update(cell["data"][:cell["size"]])
        got = sha256()
        for subset in (cells[:3], cells[3:5], cells[5:]):
            digest_batch(got, subset, scratch)
        self.assertEqual(got.digest(), expected.digest())
        for key, value in (("size", 1347), ("peer", 0)):
            altered = cells.copy()
            altered[key][4] = value
            with self.assertRaisesRegex(ValueError, "foreign_or_wrong_length"):
                digest_batch(sha256(), altered, scratch)


if __name__ == "__main__":
    unittest.main()
