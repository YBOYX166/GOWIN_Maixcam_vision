"""Byte parity against the Python sender before a paired pacing experiment."""
from hashlib import sha256
from time import perf_counter
import unittest
from zlib import crc32

from native_source import NativeCamera, NativeSender
from packet_walk import (Ledger, PacketCamera, ProjectedPayload, SEED, Sender, TOTAL,
                         native, np, w)
from one_ahead import History, OneAhead, room


class NativeSource(unittest.TestCase):
    def setUp(self):
        room()

    def tearDown(self):
        room()

    def test_01_all_1830_rows_including_abi_and_padding(self):
        camera = ProjectedPayload(SEED)
        poses = [(None, 0)] + [(angle, 0) for angle in camera.left.angles]
        camera.templates(poses)
        reference, fast = Sender(), NativeSender()
        for tx in (reference, fast):
            # Neither encoder should write a clock, the peer flag or slack
            # bytes, even after the same ring has already held another frame.
            rows = np.frombuffer(tx.storage, np.uint8).reshape(TOTAL, native.STRIDE)
            rows[:, native.ABI.size+w.LENGTH:] = 0x69
            tx.times[:] = np.arange(TOTAL, dtype="<f8") + .125
            tx.packets[:] = 0xa5
        for j, seq in enumerate((1, 27, 255, 256, 271, 576, 65537)):
            proof = camera.payload(poses[j % len(poses)], False)[:3]
            packed = camera.packed
            a = reference.originals(seq, packed, proof)
            b = fast.originals(seq, packed, proof)
            self.assertEqual(a, b)
            self.assertTrue(reference.storage == fast.storage, ("originals", seq))
            reference.trailer(packed, a)
            fast.trailer(packed, b)
            self.assertTrue(reference.storage == fast.storage, ("trailer", seq))
            self.assertEqual(crc32(packed), proof[0])

    def test_02_buffer_bounds_and_input_alias(self):
        camera = ProjectedPayload(SEED)
        proof = camera.payload((None, 0), False)[:3]
        tx = NativeSender()
        packed = camera.packed
        terminal = tx.originals(1, packed, proof)
        head = terminal[:w.HEAD.size]
        dst, capacity, src, size = tx._buffers(packed)
        before = crc32(tx.storage)
        for args in ((dst, capacity-1, src, size, head, len(head)),
                     (dst, capacity, src, size-1, head, len(head)),
                     (dst, capacity, dst, size, head, len(head)),
                     (dst, capacity, src, size, head, len(head)-1)):
            self.assertEqual(tx.lib.analytic_originals(*args), 1)
        self.assertEqual(tx.lib.analytic_trailer(dst, capacity-1, src, size, terminal,
                                                 len(terminal), proof[0]), 1)
        with self.assertRaisesRegex(ValueError, "packed_layout"):
            tx.originals(2, packed[:, ::-1], proof)
        self.assertEqual(before, crc32(tx.storage))

    def test_03_terminal_and_payload_not_interchangeable(self):
        camera = ProjectedPayload(SEED)
        proof = camera.payload((camera.left.angles[0], 0), False)[:3]
        tx, packed = NativeSender(), camera.packed
        first = tx.originals(1, packed, proof)
        last = tx.originals(2, packed, proof)
        for broken in (last[:-1], last[:-1] + bytes([last[-1] ^ 1])):
            with self.assertRaisesRegex(ValueError, "incomplete_live"):
                tx.trailer(packed, broken)
        with self.assertRaisesRegex(ValueError, "bad_live_certificate"):
            tx.trailer(packed, first)
        view = memoryview(packed).cast("B")
        view[0] ^= 1
        with self.assertRaisesRegex(ValueError, "bad_live_certificate"):
            tx.trailer(packed, last)
        view[0] ^= 1
        wrong = tx.originals(2, packed, (proof[0] ^ 1, *proof[1:]))
        with self.assertRaisesRegex(ValueError, "bad_live_certificate"):
            tx.trailer(packed, wrong)

    def test_04_real_decoder_still_rejects_bad_counts(self):
        cam = NativeCamera(SEED, Ledger())
        crc, invalid, excluded, _ = cam.payload((cam.left.angles[0], 0), False)
        with self.assertRaisesRegex(ValueError, "native_delivery"):
            cam.decode(1, 0, (crc, invalid, excluded+1))
        self.assertEqual(cam.decoder.counts["point_count"], 1)
        self.assertFalse(cam.ledger.samples)
        self.assertIsNone(cam.decoder.last_delivery)

    def _small_path(self, factory):
        ledger = Ledger()
        camera = factory(SEED, ledger)
        poses = [(a, 0) for a in camera.left.angles] + [(None, 0)]
        camera.templates(poses)
        self.assertIs(type(camera.sender).transmit, Sender.transmit)
        self.assertIs(type(camera).decode, PacketCamera.decode)
        history = History(offload=True)
        pipe = OneAhead(camera, history.worker, perf_counter())
        planes = sha256()
        try:
            pipe.issue(1, poses[0], history)
            for seq in range(1, len(poses)+1):
                f, full, t = pipe.take(seq, history)
                self.assertIsNone(full)
                self.assertTrue(t.due <= f.first_s <= f.complete_s <= t.ready <= t.taken)
                if seq < len(poses):
                    pipe.issue(seq+1, poses[seq], history)
                for plane in (f.q, f.conf, f.trusted, f.preview):
                    self.assertFalse(plane.flags.writeable)
                    planes.update(plane)
                del f
        finally:
            pipe.close()
            history.close()
        evidence = ledger.report(len(poses))
        self.assertEqual(evidence["lost_original"], 91)
        self.assertEqual(evidence["lost_parity"], 29)
        self.assertGreater(evidence["minimum_fast_packets"], 1700)
        return (evidence["receipts_sha256"], evidence["decoder"], planes.hexdigest())

    def test_05_same_native_batch_and_restored_planes(self):
        reference = self._small_path(PacketCamera)
        self.assertEqual(reference, self._small_path(NativeCamera))


if __name__ == "__main__":
    unittest.main()
