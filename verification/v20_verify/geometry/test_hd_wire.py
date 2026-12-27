"""One OSH4 STILL burst, followed by fresh LIVE Q6 and a removal challenge.

This is an in-memory integration test. Packet timestamps are simulated, so
they must not be reported as a live link or display throughput.
"""
from dataclasses import replace
from pathlib import Path
import sys
import unittest

import hd_scene as sim
from hd_scene import cv2, np
from geometry_v11.v20 import hd, wire

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fixture


class TestSyntheticWire(unittest.TestCase):
    def test_measure_and_reject_stale(self):
        cv2.setNumThreads(1)
        decoder = wire.Decoder(fixture.TEST)
        camera = sim.camera("hd_crop")
        scene = list(sim.matrix(True))[1]

        def send(frame, seq, full):
            packets = fixture.packets(fixture.pack(frame, full), seq)
            accepted = fixture.feed(decoder, packets, start=1. + .07 * seq)
            self.assertEqual(len(accepted), 1, decoder.counts)
            incoming = accepted[0]
            np.testing.assert_array_equal(incoming.q, frame["disp_q"])
            self.assertEqual(incoming.full, full)
            if full:
                self.assertFalse(incoming.pixels.flags.writeable)
                self.assertEqual(incoming.pixels.tobytes(), frame.tobytes())
            else:
                self.assertIsNone(incoming.pixels)
            return incoming

        shots = tuple(send(f, i + 1, True) for i, f in enumerate(sim.frames(scene, camera)))
        self.assertTrue(all(current.follows(old) for old, current in zip(shots, shots[1:])))
        box, audit = hd.reconstruct(tuple(f.pixels for f in shots), camera)
        self.assertIsNotNone(box, audit)
        proof = hd.prepare_q6(camera, box)
        next_shot = replace(scene, seed=scene.seed + 30)
        live = send(next(sim.frames(next_shot, camera)), 9, False)
        self.assertFalse(live.follows(shots[-1]))
        self.assertTrue(proof(live.q, live.trusted)["ok"])
        self.assertIsNone(hd.reconstruct([live.pixels] * 8, camera)[0])
        cleared = replace(scene, seed=scene.seed + 60, form="empty")
        blank = send(next(sim.frames(cleared, camera)), 10, False)
        self.assertTrue(blank.follows(live))
        self.assertFalse(proof(blank.q, blank.trusted)["ok"])
        print("synthetic OSH4", dict(decoder.counts), "model_mm",
              [round(v, 3) for v in box["dims"]], "cleared", proof(blank.q, blank.trusted)["reason"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
