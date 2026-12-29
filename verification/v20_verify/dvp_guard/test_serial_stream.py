"""Synthetic and split-byte regression only. No serial hardware or sample files."""
import binascii
import struct
import unittest

if __package__:
    from .serial_stream import MASK, SerialStream
else:
    from serial_stream import MASK, SerialStream


def seal(body):
    assert len(body) == 22
    return bytes(body) + struct.pack("<H", binascii.crc_hqx(body, 0xffff))


def status(fid, lost=0, stale=0):
    return struct.pack("<HBBIihHI", 0x39a5, 0xa8, 0, fid, -80, 0, stale, lost)


def abort(fid, cause=2, overrun=0, x=0, revision=1, left=0):
    word = (0x4da5 | fid << 16 | left << 48 | x << 112 | 7 << 122 | cause << 132
            | 0x8000 << 148 | revision << 164 | overrun << 167 | 0xc2 << 168)
    return seal(word.to_bytes(22, "little"))


def camera(fid, kind=0xc1):
    return seal(struct.pack("<HII11xB", 0x4da5, fid, 0xc1000010, kind))


def region(fid, epoch=99):
    return seal(struct.pack("<HI8xIHBB", 0x4ea5, fid, 0x4da539a5, epoch, 0x60, 0xd1))


def panel():
    return seal(struct.pack("<HBHB16x", 0x5fa5, 0, 0x39a5, 0x10))


def parse(*chunks):
    stream = SerialStream()
    for chunk in chunks:
        stream.push(chunk)
    return stream.finish(), list(stream.events())


class SerialStreamTest(unittest.TestCase):
    def test_every_split_nested_sync_and_late_event(self):
        fid = 0x4da539a5
        blob = (camera(fid-1, 0xc0) + camera(fid-1) + region(fid-1)
                + status(fid, 42) + panel() + status(fid+1, 43)
                + seal(b"\xa5\x3b" + status(5)) + abort(fid))
        expected = parse(blob)
        counts, (row,) = expected
        for name in ("c1", "d1", "waiting", "echo", "panel_status", "c2", "matched_c2",
                     "observed_lost", "matched_lost", "adjacent_edges"):
            self.assertEqual(counts[name], 1)
        self.assertEqual(counts["a539"], 2)
        self.assertEqual(row["id"], fid)
        self.assertTrue(all(type(v) is int for v in (*counts.values(), *row.values())))
        for split in range(len(blob) + 1):
            self.assertEqual(parse(blob[:split], blob[split:]), expected)
        self.assertEqual(parse(*(bytes((b,)) for b in blob)), expected)

    def test_documented_synthetic_c2_and_overrun(self):
        raw = bytes.fromhex("a54d78563412ffc48e3000c58e0000b0232e000098c2354d")
        counts, (r,) = parse(raw)
        self.assertEqual((r["id"], r["x"], r["y"], r["cause"], r["core"]),
                         (0x12345678, 0, 236, 0x2e2, 0x8000))
        self.assertEqual((r["left_bytes"], r["left_row"], r["left_reasons"], r["right_bytes"]),
                         (1279, 236, 0x30, 1280))
        self.assertEqual((counts["overrun_seen"], counts["unmatched_c2"]), (1, 1))
        self.assertEqual(r["lost_delta"], -1)

    def test_each_corrupted_byte_and_resync(self):
        raw = abort(0x39a54da5)
        for i in range(24):
            damaged = bytearray(raw)
            damaged[i] ^= 1
            counts, rows = parse(damaged, abort(99))
            self.assertEqual([r["id"] for r in rows], [99], i)
            self.assertEqual(counts.get("a539", 0), 0)
            self.assertFalse(counts["partial_bytes"])

    def test_pollution_and_partial_records(self):
        raw = abort(42)
        for n in range(1, 24):
            counts, rows = parse(b"noise", raw[:n])
            self.assertEqual((counts["discarded_bytes"], counts["partial_bytes"], rows), (5, n, []))
            counts, rows = parse(raw[:n], abort(43))
            self.assertEqual([r["id"] for r in rows], [43])
        # A valid-looking unprotected record must never supersede protected C2.
        counts, rows = parse(status(41)[:16], raw)
        self.assertEqual([r["id"] for r in rows], [42])
        self.assertEqual(counts["a539"], 0)
        # A corrupt protected body contains an entire, plausible A539.
        broken = bytearray(seal(b"\xa5\x3b" + status(41)))
        broken[-1] ^= 1
        counts, rows = parse(broken, raw)
        self.assertEqual(counts["a539"], 0)
        self.assertEqual((counts["bad_crc"], rows[0]["id"]), (1, 42))

    def test_bad_payload_and_invalid_eye(self):
        bad_status = bytearray(status(2))
        bad_status[3] = 0xff
        counts, rows = parse(abort(1, revision=2), abort(2, cause=0), abort(3, left=17),
                             camera(4, 0xcd), region(5, 98), bad_status, abort(6))
        self.assertEqual([r["id"] for r in rows], [6])
        self.assertEqual((counts["bad_payload"], counts["bad_a539"]), (5, 1))

    def test_wrap_and_duplicate(self):
        a, b, c = status(MASK, MASK), status(0), abort(MASK, overrun=1)
        counts, (r,) = parse(a, a, c, c, b)
        self.assertEqual((r["lost_delta"], r["matched"]), (1, 1))
        self.assertEqual((counts["a539_duplicate"], counts["c2_duplicate"]), (1, 1))
        self.assertEqual((counts["c2_unique"], counts["matched_c2"], counts["matched_lost"]), (1, 1, 1))
        self.assertNotIn("a539_reversed", counts)
        self.assertEqual(counts["overrun_seen"], 1)

    def test_commit_conflict_reversal_and_counter_resets(self):
        a, b, c = status(7, 30), status(8, 31), abort(7)
        for stream in (a+b+c+camera(7), a+b+c+region(7), a+b+c+abort(7, x=10),
                       a+b+c+status(7, 31), a+b"noise"+c+b, b+a+c,
                       a+c+status(8, 0), a+c+status(9, 31), a+c+status(8, 31, 1),
                       status(7, 30, 65535) + c + b, a+c+status(8, 32)):
            counts, (r,) = parse(stream)
            self.assertEqual((counts["unmatched_c2"], r["matched"]), (1, 0))
        counts, (r,) = parse(a, c, status(8, 32))
        self.assertEqual(counts["unmatched_lost"], 2)
        counts, (r,) = parse(a, c, status(8, 29))
        self.assertEqual((counts["uncertain_edges"], r["lost_delta"]), (1, -3))

    def test_interruption_is_one_c2_and_two_losses(self):
        a, c = status(MASK, MASK), abort(MASK, cause=4)
        for delay, stream in ((0, a+c+status(0, 1)), (1, a+status(0, MASK)+c+status(1, 1))):
            counts, (r,) = parse(stream)
            self.assertEqual((r["delayed"], counts["matched_c2"], counts["matched_lost"]), (delay, 1, 2))
            self.assertEqual(counts["unmatched_lost"], 0)
        counts, (r,) = parse(a, c, status(0, 1), camera(0))
        self.assertEqual((counts["conflicted_c2"], r["matched"]), (1, 0))
        counts, rows = parse(a, c, status(0, MASK), abort(0), status(1, 1))
        self.assertEqual((counts["unmatched_lost"], len(rows)), (2, 2))

    def test_crc_errors_block_alignment_and_preserve_next_clean_edge(self):
        bad = bytearray(panel())
        bad[-2] ^= 1
        counts, rows = parse(status(5), abort(5), bad, status(6, 1), abort(6), status(7, 2))
        self.assertEqual([row["matched"] for row in rows], [0, 1])
        self.assertEqual((counts["bad_crc"], counts["uncertain_edges"], counts["observed_lost"]),
                         (1, 1, 1))
        self.assertEqual((counts["matched_c2"], counts["unmatched_c2"]), (1, 1))

    def test_bounded_finish_and_camera_dispatch(self):
        captured = []

        def custom(packet):
            captured.append(packet[21])
            return dict(kind="commit", loc_errors=0, pair=9)

        s = SerialStream(custom)
        s.push(b"X" * 4095 + camera(9) + abort(10) + b"\xa5")
        with self.assertRaises(ValueError):
            list(s.events())
        result = s.finish()
        self.assertEqual((result["partial_bytes"], captured), (1, [0xc1]))
        self.assertEqual(s.finish(), result)
        with self.assertRaises(ValueError):
            s.push(b"")
        with self.assertRaises(OverflowError):
            SerialStream(max_ids=1).push(abort(10)+abort(11))


if __name__ == "__main__":
    unittest.main()
