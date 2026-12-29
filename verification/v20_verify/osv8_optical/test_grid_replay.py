"""Generated arrays only. The real executable is launched only by --smoke."""
from dataclasses import replace
import json
import struct
import unittest
from unittest.mock import patch

if __package__:
    from . import grid_replay as gr
else:
    import grid_replay as gr

np = gr.np


def burst():
    # Distinct constant test fields, read-only and deliberately non-contiguous.
    return np.broadcast_to(np.arange(16, dtype="u1").reshape(8, 2, 1, 1),
                           (8, 2, gr.H, gr.W))


class Replay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cal = gr._camera()
        cls.grid, cls.cam = gr._grid(cls.cal)
        cls.maps = gr._maps(cls.grid)

    def test_only_six_exact_migrations(self):
        for kind, (_, _, files) in gr.LOCKS.items():
            for leaf in files:
                old = "docs/v11_verify/"+leaf
                expected = gr.ROOT/"verification/v11_verify"/leaf
                self.assertEqual(gr._location(kind, old), expected)
                self.assertEqual(gr._location(kind, old.replace("/", chr(92))), expected)
        for bad in ("docs/v11_verify/metric_core.cpp", "docs/v11_verify/unknown.cpp",
                    "docs/v11_verify/../grid_core.cpp", gr.SOURCES+"../test.v",
                    "verification/v11_verify/grid_core.cpp", ".sim_out/v11/other/obj/grid.exe"):
            with self.assertRaises(ValueError):
                gr._location("grid", bad)

    @unittest.skipUnless(gr.ENGINE.is_file(), "local signed E98 builds required for this binding test")
    def test_lock_binding_never_runs_and_tamper_is_rejected(self):
        with patch.object(gr.subprocess, "run", side_effect=AssertionError("no subprocess")):
            ctx = gr.bind()
            ctx._check()
            self.assertEqual(set(ctx.cam), set(gr.CAMERA))
            self.assertEqual(ctx.cam, self.cam)
            self.assertEqual(len(ctx.seal), 64)
            self.assertEqual(ctx.binding["epoch"], 98)
            self.assertFalse(ctx.binding["swap"])
            self.assertEqual(ctx.binding["locks"]["grid"]["exe_sha256"],
                             "0d22a24fded7c305fa8f26c90e70eb342484e1cf81a6bf2128d301985439555c")
            self.assertNotIn(str(gr.ROOT), json.dumps(ctx.binding))
            changed = ctx.cam
            changed["fx"] = 1.
            self.assertNotEqual(ctx.cam, changed)
            with self.assertRaises(ValueError):
                replace(ctx, grid=bytes(len(ctx.grid))).run(burst())
            with self.assertRaises(ValueError):
                replace(ctx, maps=ctx.maps.copy()).run(burst())
            with self.assertRaisesRegex(ValueError, "locked_input_changed"):
                with patch.object(gr, "_file", return_value="0"*64):
                    gr.bind()

    def test_calibrated_map_and_camera(self):
        self.assertAlmostEqual(self.cam["baseline_mm"], 30.1845670416725, places=8)
        self.assertAlmostEqual(self.cam["fx"], 613.250049361691, places=8)
        self.assertAlmostEqual(self.cam["d_cx"], 0.)
        self.assertEqual(len(self.grid), 10168)
        self.assertEqual(gr.zlib.crc32(self.grid), 0x89bd83fb)
        self.assertFalse(self.maps.flags.writeable)
        nodes = np.frombuffer(self.grid, "<i2").reshape(31, 41, 4)
        # The independent full precision oracle operates on small aligned tiles.
        for k in (0, 1):
            for y, x in ((0, 0), (160, 352), (416, 576)):
                tile = nodes[y//16:y//16+5, x//16:x//16+5, 2*k:2*k+2]
                expected = gr.lut.lut_grid_to_pixel_coords_q4(tile, 64, 64)
                np.testing.assert_array_equal(self.maps[k, :, y:y+64, x:x+64], expected)
        modified = json.loads(json.dumps(self.cal))
        modified["K1"][0][2] += 2.
        with self.assertRaises(ValueError):
            gr._grid(modified)

    def test_integer_rounding_and_invalid_last_column(self):
        src = np.random.default_rng(211).integers(0, 256, size=(24, 53), dtype="u1")
        v, u = np.mgrid[-1:25, -1:54].astype(np.int32)
        x, y = 16*u+(v & 15), 16*v+(u & 15)
        expected = gr.lut.remap_bilinear_fixed(src, x, y)
        np.testing.assert_array_equal(gr._sample(src, x, y), expected)
        edge = np.array([[13, 14], [7, 150]], np.uint8)
        np.testing.assert_array_equal(gr._sample(edge, [0, 8, 16, -1], [0]*4), [13, 14, 0, 0])

    def test_exact_control_then_interleaved_raw_then_rect(self):
        raw = burst()
        stream, data = gr._pack(raw, self.grid, self.maps)
        self.assertEqual(len(stream), 9840668)
        off = 0
        payload = bytearray()
        for number, size in enumerate([1024]*9+[952]):
            self.assertEqual(struct.unpack_from("<HBBHH", stream, off),
                             (0x55aa, 0x10, 98, number, size))
            payload.extend(stream[off+8:off+8+size])
            off += 10+size
        self.assertEqual(payload, self.grid)
        self.assertEqual(off, 10268)
        self.assertFalse(data.flags.writeable)
        np.testing.assert_array_equal(raw, data[:, 0].transpose(0, 3, 1, 2))
        for eye, (u, v) in enumerate(self.maps):
            valid = (u >= 0) & (v >= 0) & (u < 16*(gr.W-1)) & (v < 16*(gr.H-1))
            np.testing.assert_array_equal(data[-1, 1, :, :, eye], valid*(14+eye))

    def test_malformed_or_duplicate_input(self):
        raw = burst()
        for bad in (raw[:7], raw[:, :1], raw[:, :, :-1], raw.copy(), raw.view("i1")):
            with self.assertRaises(ValueError):
                gr._validate(bad)
        repeated = np.broadcast_to(raw[:1], raw.shape)
        with self.assertRaisesRegex(ValueError, "identical_exposure"):
            gr._pack(repeated, self.grid, self.maps)

    def test_diagnostic_sequence_integrity(self):
        log = b"GRID installed ack=10\n" + b"".join(
            f"PASS frame={i} tx=307200 rx=307200 cycles=333000 loc_bad_cycles=0\n".encode()
            for i in range(1, 9))
        self.assertEqual(gr._trace(log), ([333000]*8, [0]*8))
        for broken in (log[:-20], log+b"extra\n", log.replace(b"ack=10", b"ack=9"),
                       log.replace(b"rx=307200", b"rx=307199"), log.replace(b"frame=2", b"frame=1")):
            with self.assertRaises(ValueError):
                gr._trace(broken)

    def test_reject_bad_axial_flag_reserved_disparity_and_short_record(self):
        with self.assertRaises(ValueError):
            gr._outputs([], b"")
        rows = np.zeros((gr.N, gr.H, gr.W), gr.CODE)
        data = np.zeros((gr.N, 2, gr.H, gr.W, 2), "u1")
        body = memoryview(rows).cast("B")
        rows[0, 0, 0]["conf"] = 1
        with self.assertRaisesRegex(ValueError, "axis flag mismatch"):
            gr._outputs(data, body)
        rows[0, 0, 0]["disp_q"] = 6144
        with self.assertRaisesRegex(ValueError, "reserved code"):
            gr._outputs(data, body)

    def test_image_array_layout_only(self):
        raw = burst()
        stream, data = gr._pack(raw, self.grid, self.maps)
        rows = np.zeros((gr.N, gr.H, gr.W), gr.CODE)
        rows["disp_q"] = 22*64
        rows["conf"] = 66
        rows["conf"][:, 4:-4, 4:-4] |= 1
        frames, counts = gr._outputs(data, memoryview(rows).cast("B"))
        self.assertEqual(len(frames), 8)
        self.assertEqual(counts, [(gr.H-8)*(gr.W-8)]*8)
        for i, f in enumerate(frames):
            self.assertEqual(f.dtype, gr.wire.DTYPE)
            self.assertTrue(f.flags.c_contiguous and not f.flags.writeable)
            self.assertEqual(f.shape, (gr.H, gr.W))
            np.testing.assert_array_equal(f["raw_left"], raw[i, 0])
            np.testing.assert_array_equal(f["right"], data[i, 1, :, :, 1])
            np.testing.assert_array_equal(f["disp_q"], rows["disp_q"][i])
            np.testing.assert_array_equal(f["conf"], rows["conf"][i])
        self.assertEqual(len(stream), 9840668)


if __name__ == "__main__":
    unittest.main()
