"""Source-only checks. No native sender, socket, session or machine data."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from hashlib import sha256
from struct import unpack_from
import unittest
from weakref import ref
from zlib import crc32

from triple_source import (AGE, CLOSE, DirectCamera, PERIOD, PROFILE, Projector,
                           QUOTA, SEED, SLOTS, TOTAL, TripleSource, _compact, _loss,
                           _reply, carrier, codec, identity, np, order, w, warp)
from packet_walk import Sender, losses, repair, room
from reference import generate, live


def scene(fault):
    src = TripleSource(fault=fault, sender=Sender())
    pose = (src.left.angles[0], 0)
    src.templates([pose])
    return src, pose


class Source(unittest.TestCase):
    def setUp(self):
        room()

    def tearDown(self):
        room()

    def test_true_grid_and_both_raw_eyes(self):
        grid, key, checksum = identity()
        g, _ = warp.parse(grid)
        for eye in range(2):
            np.testing.assert_array_equal(g[:, :, eye, 0], warp.X*16)
            np.testing.assert_array_equal(g[:, :, eye, 1], warp.Y*16)
        self.assertEqual((key, checksum), (sha256(grid).hexdigest(), crc32(grid)))
        maps = codec.Maps(grid, key)
        old, control = Projector(SEED), DirectCamera(SEED)
        self.assertEqual(control.grid_sha, key)
        poses = [(None, 0), (old.left.angles[0], 0), (old.left.angles[0], 0)]
        old.templates(poses)
        control.templates(poses)
        with ThreadPoolExecutor(1) as worker:
            for seq, pose in enumerate(poses, 1):
                old_live, raw = old.capture(seq, pose, True)
                new, job = control.capture(seq, pose, True, worker=worker)
                full = job.result()
                self.assertNotEqual(old_live.crc, new.crc)
                self.assertFalse(full.pixels.flags.writeable)
                self.assertEqual(crc32(full.pixels), full.crc)
                for eye, name in enumerate(("left", "right")):
                    original = raw.pixels["raw_"+name]
                    self.assertTrue(np.array_equal(full.pixels["raw_"+name], original))
                    self.assertTrue(np.array_equal(full.pixels[name], maps.render(eye, original)))
                expected = live(full.pixels)
                self.assertEqual(expected, memoryview(control.packed).cast("B"))
                self.assertEqual(crc32(expected), new.crc)
                self.assertTrue(all(np.array_equal(a, b) for a, b in (
                    (raw.q, full.q), (raw.conf, full.conf), (raw.trusted, new.trusted))))
                self.assertTrue(np.array_equal(new.preview, (full.preview >> 4)*17))
                del full, job, new, raw, old_live

    def test_control_and_mixed_erasures(self):
        for g in range(1, 4):
            for done in (False, True):
                reply = _reply(101*g, g, done)
                self.assertEqual((len(reply), reply[:4], reply[4]), (44, b"OHA4", 0 if done else 3))
                self.assertEqual(unpack_from(">III", reply, 32),
                                 (101*g, g if done else g-1, crc32(reply[:-4])))
        wire = carrier(0, 0)
        dropped = _loss("burst", 0, wire, (1799, 30))
        self.assertEqual(dropped, tuple(range(26, 56)))
        hist = [~wire[i] for i in dropped if wire[i] < 0]
        self.assertEqual(hist, list(range(5)))
        self.assertEqual(len({order.ordinal(i)//codec.N for i in hist}), 5)
        pair = _loss("double", 0, wire, (0, 30))
        self.assertEqual([order.ordinal(~wire[i]) for i in pair], [0, 1])
        self.assertEqual(_loss("clean", 0, wire, (0, 30)), ())
        for k in (-1, 1, 82):
            stream = carrier(k, 0)
            for start, n in ((0, 30), (885, 30), (1799, 30)):
                masked = _loss("burst", k, stream, (start, n))
                self.assertEqual([stream[i] for i in masked], list(range(start, start+n)))

    def test_template_lifetime_across_prefetch_capture_and_catalogue_reuse(self):
        src = TripleSource(fault="clean", sender=Sender())
        direct = DirectCamera(SEED)
        a, b = (src.left.angles[0], 0), (src.left.angles[1], 0)
        empty = (None, 0)
        poses = (empty, a, empty, b, a, b)
        self.assertEqual(src.templates(iter(poses)), direct.templates(poses))
        refs = {p: (ref(mono), ref(q))
                for p, (mono, q, _) in src.optics.prepared.items()}

        def encode(seq, pose):
            c = src.prepare(seq, pose)
            src.emit(c)
            return c

        with ThreadPoolExecutor(1) as encoder, ThreadPoolExecutor(1) as history:
            # The final two scheduled uses both require RAW capture. Then
            # request the first pose again, as in a reusable template probe.
            for seq, pose in enumerate(poses+(a, a), 1):
                pending = encoder.submit(encode, seq, pose)
                live_frame, still = direct.capture(seq, pose, seq >= 5, worker=history)
                c = pending.result()
                if seq == 1:
                    src.authorize(1, 1)
                self.assertEqual(c.proof, (live_frame.crc, live_frame.invalid,
                                           live_frame.excluded, live_frame.commit_ticks))
                self.assertEqual(memoryview(src.optics.packed).cast("B"),
                                 memoryview(direct.packed).cast("B"))
                if still is not None:
                    self.assertTrue(src.check_still(still.result()))
                if seq <= len(poses):
                    remaining = set(poses[seq:])
                    self.assertEqual(set(src.optics.prepared), remaining)
                    for key, arrays in refs.items():
                        for index, weak in enumerate(arrays):
                            if key in remaining:
                                self.assertIs(weak(), src.optics.prepared[key][index])
                            else:
                                self.assertIsNone(weak())
                elif seq == len(poses)+1:
                    reused = src.optics.prepared[a]
                else:
                    self.assertIs(src.optics.prepared[a], reused)
                self.assertEqual(set(direct.prepared), set(poses))
                del live_frame, still
        report = src.report()
        self.assertEqual(report["inspected"], [5, 6, 7, 8])
        self.assertEqual(report["native_sha256"], direct.native_sha256)
        self.assertEqual(report["released_sha256"], direct.native_sha256)

    def test_prepared_rows_are_single_use_and_authorization_is_bounded(self):
        src, pose = scene("burst")
        with self.assertRaises(ValueError):
            src.authorize(1, 1)
        draws = losses(SEED)
        with ThreadPoolExecutor(1) as worker:
            for seq in range(1, 5):
                c = src.prepare(seq, pose)
                start, count = next(draws)
                self.assertEqual(c.drops, tuple(range(start, start+count)))
                if seq == 1:
                    with self.assertRaises(ValueError):
                        src.authorize(1, 1)
                    with self.assertRaises(ValueError):
                        src.prepare(2, pose)
                rows = src.emit(c)
                self.assertEqual(rows.shape, (TOTAL-count, w.LENGTH))
                self.assertTrue(np.array_equal(rows[:start], c.rows[:start]))
                self.assertTrue(np.array_equal(rows[start:], c.rows[start+count:]))
                proof = repair.Receipt(seq, round(seq*PERIOD), c.proof[0], 0, c.holes)
                packed = bytearray(src.optics.packed.tobytes())
                with self.assertRaises(ValueError):
                    src.check_live(seq, packed, replace(proof, recovered=()))
                packed[37] ^= 1
                with self.assertRaises(ValueError):
                    src.check_live(seq, packed, proof)
                packed[37] ^= 1
                self.assertTrue(src.check_live(seq, packed, proof))
                with self.assertRaises(ValueError):
                    src.emit(c)
                if seq == 3:
                    worker.submit(src.authorize, 1, 1).result()
                    with self.assertRaises(ValueError):
                        src.authorize(1, 1)
                self.assertEqual(bool(c.control), seq == 4)
        self.assertEqual(src.report()["counts"]["checked_live"], 4)
        with self.assertRaises(ValueError):
            src.authorize(2, 4)

    def test_one_complete_service_and_reference_packets(self):
        src, pose = scene("clean")
        direct = DirectCamera(SEED)
        direct.templates([pose])
        first, packets, checked = 5, 0, 0
        expected = None
        for seq in range(1, first+CLOSE+1):
            c = src.prepare(seq, pose)
            rows = src.emit(c)
            if seq == 1:
                src.authorize(1, seq)
            self.assertEqual(c.generation, int(seq >= first-1))
            self.assertEqual(c.first, first if seq >= first-1 else 0)
            if seq % 16 == 0:
                room()
            self.assertEqual(rows.shape, (len(c.wire), w.LENGTH))
            self.assertTrue(rows.flags.c_contiguous)
            self.assertEqual(bool(c.control), seq in (first-1, first+CLOSE))
            if seq < first+SLOTS:
                f, full = direct.capture(seq, pose, seq >= first)
                self.assertEqual((f.crc, f.invalid, f.excluded, f.commit_ticks), c.proof)
                self.assertEqual(src.live_crc[seq], f.crc)
                self.assertEqual(c.still is not None, full is not None)
                if full:
                    proof = (full.crc, full.invalid, full.excluded, AGE, f.crc)
                    self.assertEqual(c.still, proof)
                    self.assertEqual(src.native_crc[seq], full.crc)
                    if seq == first:
                        # Independent reference encoder, including both proof
                        # copies, stripe parity and transaction metadata.
                        expected = order.transmit(generate(
                            full.pixels, profile=PROFILE, seq=seq, tick=f.tick,
                            dt=0, ll=865, lr=865, grid=src.grid_crc,
                            burst=1, slot=0, age=AGE))
                        with self.assertRaises(ValueError):
                            src.check_still(replace(full, crc=full.crc ^ 1))
                    # Only exercise the byte oracle here. No Join or release
                    # authorization is claimed by this source-only test.
                    self.assertTrue(src.check_still(full))
                    del full
                del f
            if c.replay >= 0:
                self.assertEqual(len(c.wire)-TOTAL, QUOTA if c.replay < 82 else 96)
                for pos, item in enumerate(c.wire):
                    if item >= 0:
                        continue
                    if packets < codec.TOTAL:
                        self.assertEqual(rows[pos].tobytes(), next(expected))
                        checked += 1
                        if checked == codec.TOTAL:
                            self.assertIsNone(next(expected, None))
                            expected = None
                    else:
                        n, tx = divmod(packets, codec.TOTAL)
                        self.assertEqual(w.HEAD.unpack_from(rows[pos])[:3],
                                         (b"OHX1", first+n, order.ordinal(tx)))
                    packets += 1
        self.assertEqual((checked, packets), (codec.TOTAL, SLOTS*codec.TOTAL))
        report = src.report()
        self.assertEqual(report["queued_slots"], 0)
        self.assertEqual(report["peak_slots"], 8)
        self.assertEqual(report["inspected"], list(range(first, first+SLOTS)))
        self.assertEqual(report["native_sha256"], report["released_sha256"])
        self.assertEqual(direct.native_sha256, report["native_sha256"])
        self.assertEqual(report["missing_ohx1"], [])
        self.assertEqual(report["counts"]["controls"], 2)
        self.assertEqual(report["counts"]["ohx1"], packets)
        self.assertEqual(report["counts"]["data_sent"], (first+CLOSE)*TOTAL+packets)

    def test_transposed_damage_positions_report_original_ordinal(self):
        src, _ = scene("double")
        # Exercise the compact counter log without making two more exposures.
        src.events.extend([
            dict(generation=1, first=31, replay=0, missing_history=(0, 6)),
            dict(generation=2, first=151, replay=10, missing_history=(59, 60)),
        ])
        self.assertEqual(src.report()["missing_ohx1"],
                         [[1, 31, 0], [1, 31, 1], [2, 151, 1979], [2, 152, 0]])

    def test_fixture_cannot_silently_drop_five_extra_bits(self):
        field = np.zeros((1, 8), w.DTYPE)
        field["conf"][0, 3] = 1
        with self.assertRaisesRegex(ValueError, "nonzero_confidence_residue"):
            _compact(1, field, ())


if __name__ == "__main__":
    unittest.main()
