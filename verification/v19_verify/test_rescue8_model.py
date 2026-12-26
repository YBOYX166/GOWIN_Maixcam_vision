"""RS81 synthetic checks only. Default is the small standard-library suite.

--full adds VGA scalar replays. --native also exercises the installed original
OSR3 decoder in memory after its usual DLL checks. Nothing is compiled here.
"""
from array import array
from hashlib import sha256
from pathlib import Path
import struct
import sys
import unittest
import zlib

import osr3_codec as osr
import rescue8_model as r


CAL = 0x52533831
PROFILE = osr.Profile(CAL, False, tuple(65536*30*n for n in (1, 315, 251, 620)), 620*30*64)
PREVIOUS = 0xffffffff
PRIOR_TICK = (1 << 64)-500000
TICK = 142513
FULL = __name__ == "__main__" and ("--full" in sys.argv or "--native" in sys.argv)
NATIVE = __name__ == "__main__" and "--native" in sys.argv


def toggle(data, byte):
    return data[:byte]+bytes([data[byte]^1])+data[byte+1:]


def refresh_side_crc(data, byte):
    # Damage a field *and* recompute the outer CRC to exercise deeper gates.
    changed = toggle(data, byte)[:-4]
    return changed+struct.pack(">I", zlib.crc32(changed))


def omit(packets, *holes):
    return [p for i, p in enumerate(packets) if i not in holes]


def envelopes():
    """Artificial patterns for algebra tests only, no valid scene certificate."""
    original = []
    for i in range(osr.COUNT):
        end = i == osr.LAST
        header = osr.HEADER.pack(b"OSR3", 0, i, 1067, 640, 480, CAL, 99, 0,
                                 0x12345678 if end else 0, 14+int(end), 6, 9, 5)
        data = (struct.pack(">Q", TICK)+bytes(1384) if end
                else struct.pack(">HH", i, (13*i)^0x8976)*348)
        original.append(header+data)
    return original


class Striping(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = envelopes()
        cls.side = r.encode(cls.source, PROFILE, 0)

    def test_wire_bytes(self):
        self.assertEqual(tuple(len(b) for b in self.side), (1468,)*8)
        crc = zlib.crc32(b"".join(self.source))
        for k, side in enumerate(self.side):
            self.assertEqual(side[:40], struct.pack(">4sIIHhBBBBHHQII", b"RS81", 0, CAL, 99, 0,
                             14, k, 8, 5, 1067, 1424, TICK, 0x12345678, crc))
            self.assertEqual(zlib.crc32(side[:-4]), int.from_bytes(side[-4:], "big"))
            for pos in (0, 9, 31, 32, 127, 128, 813, 1423):
                expected = 0
                for i in range(k+1, 1066, 8):
                    expected ^= self.source[i][pos]
                self.assertEqual(expected, side[40+pos])
        self.assertEqual([sum(r.stripe(i) == k for i in r.INTERIOR) for k in range(8)], [134]+[133]*7)

    def test_boundaries_order_duplicates_and_modes(self):
        s, parity = self.source, self.side
        one = r._solve(omit(s, 1065)[::-1]+[s[0], s[-1]], [parity[0]]*2, PROFILE, 0)
        self.assertEqual(one.data, tuple(s))
        self.assertEqual((one.recovered, one.duplicates, one.side_duplicates), ((1065,), 2, 1))
        burst = omit(s, *range(49, 57))
        with self.assertRaisesRegex(ValueError, "not_one_erasure"):
            r._solve(burst, parity, PROFILE, 0)
        solved = r._solve(burst[::-1], parity[::-1], PROFILE, 0, per_stripe=True)
        self.assertEqual(solved.data, tuple(s))
        self.assertEqual(solved.recovered, tuple(range(49, 57)))
        with self.assertRaisesRegex(ValueError, "tx_order"):
            r.encode(s[::-1], PROFILE, 0)
        with self.assertRaisesRegex(ValueError, "tx_incomplete"):
            r.encode(s[:-1], PROFILE, 0)

    def test_erasure_rejections(self):
        s, parity = self.source, self.side
        for holes, reason in (((), "already_complete"), ((0,), "original_boundaries_required"),
                              ((1066,), "original_boundaries_required"), ((1, 9), "multiple_in_stripe"),
                              (tuple(range(600, 609)), "multiple_in_stripe")):
            with self.assertRaisesRegex(ValueError, reason):
                r._solve(omit(s, *holes), parity, PROFILE, 0, per_stripe=True)
        damaged = omit(s, 1)
        for extra, side, reason in (([], parity[1:], "missing_parity"),
                ([toggle(s[2], 220)], parity, "packet_conflict"),
                ([toggle(s[-1], 32)], parity, "packet_conflict"),
                ([s[1][:-1]], parity, "packet_size"),
                ([toggle(s[1], 7)], parity, "packet_header"),
                ([], parity+(refresh_side_crc(parity[0], 100),), "side_conflict"),
                ([], [toggle(parity[0], 401)], "side_crc"),
                ([], [parity[0][:-1]], "side_size"),
                ([], [refresh_side_crc(parity[0], 24)], "side_identity"),
                ([], [refresh_side_crc(parity[0], 7)], "side_identity"),
                ([], [refresh_side_crc(parity[0], 36)], "wire_crc"),
                ([], [parity[0], refresh_side_crc(parity[1], 36)], "side_binding"),
                ([], [parity[0], refresh_side_crc(parity[1], 100)], "unexpected_syndrome")):
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                r._solve(damaged+extra, side, PROFILE, 0)

    def test_swapped_skew_and_isolation(self):
        swap = osr.Profile(CAL, True, PROFILE.coefficients, PROFILE.fb_q6)
        alternate = [p[:22]+struct.pack(">h", -1)+p[24:28]+bytes([p[28] | 16])+p[29:]
                     for p in self.source]
        side = r.encode(alternate, swap, 0)
        self.assertEqual(r.HEAD.unpack_from(side[0])[4:6], (-1, 30))
        damaged = omit(alternate, 134)
        self.assertEqual(r._solve(damaged, side, swap, 0).data, tuple(alternate))
        with self.assertRaisesRegex(ValueError, "packet_header"):
            r._solve(damaged, side, PROFILE, 0)
        with self.assertRaisesRegex(ValueError, "side_identity"):
            r._solve(damaged, self.side, swap, 0)
        with self.assertRaisesRegex(ValueError, "duplicate_limit"):
            r._solve([alternate[0]]*(2*osr.COUNT+1), side, swap, 0)
        with self.assertRaisesRegex(ValueError, "side_duplicate_limit"):
            r._solve(damaged, side+side+side, swap, 0)

    def test_corrupt_and_erased_in_same_stripe(self):
        for index, pos, reason in ((9, 651, "wire_crc"), (0, 442, "wire_crc"),
                                   (1066, 24, "side_identity"), (1066, 33, "side_identity"),
                                   (1066, 132, "wire_crc"), (1066, 995, "terminal_padding")):
            packets = self.source.copy()
            packets[index] = toggle(packets[index], pos)
            with self.subTest(index=index), self.assertRaisesRegex(ValueError, reason):
                r._solve(omit(packets, 1), self.side, PROFILE, 0)

    def test_opportunity_bounds(self):
        cost = r.budget()
        self.assertEqual((cost["data_pps"], cost["extra_pps"], cost["wire_bps"]),
                         (44814, 336, 538306272))
        self.assertEqual(cost["max_packets_100us_1ms"], [5, 49])
        self.assertAlmostEqual(cost["ideal_last_side_after_terminal_us"], 166.240)
        for hole in ([0], [1066], [], [1, 9], list(range(1, 10)), list(range(1067))):
            self.assertFalse(r.opportunities(hole)["one_per_stripe"])
        self.assertTrue(r.opportunities([1, 2, 3, 4, 5, 6, 7, 8])["one_per_stripe"])
        self.assertFalse(r.opportunities([1, 2])["contiguous_control"])
        self.assertTrue(r.opportunities([134, 135])["contiguous_control"])
        self.assertTrue(r.opportunities([1065], parity_absent=[1])["one_per_frame"])
        self.assertFalse(r.opportunities([1065], parity_absent=[0])["one_per_frame"])
        for invalid in ([1, 1], [False], [1067], [-1]):
            with self.assertRaises(ValueError):
                r.opportunities(invalid)


def mapping():
    """Two different fractional maps with invalid edge taps, independent of the native plan."""
    grid = b"".join(struct.pack("<hhhh", 256*x+5, 256*y+3, 256*x-7, 256*y+11)
                    for y in range(31) for x in range(41))
    plan = array("I")
    for y in range(osr.H):
        for x in range(osr.W):
            pos = (y*640+x)*256
            plan.append(pos+53 if x < 639 and y < 479 else osr.NO_TAP)
            plan.append(pos-256+185 if x and y < 479 else osr.NO_TAP)
    return grid, memoryview(plan.tobytes()).cast("I")


def synthetic(seq, tick, salt, *, right_salt=None):
    """Analytic VGA raster with two ramps, invalid/zero Q6 and axial-support samples."""
    raw = bytearray(7*osr.N)
    if right_salt is None:
        right_salt = salt
    for y in range(480):
        for x in range(640):
            at = 7*(640*y+x)
            a, b = (7*x+13*y+salt)&255, (31*x+11*y+right_salt)&255
            # Explicit Q4 weights (5,3) and (9,11). No scalar decoder tap here.
            l = ((143*a+65*((a+7)&255)+33*((a+13)&255)+15*((a+20)&255)+128)>>8
                 if x < 639 and y < 479 else 0)
            rr = ((35*((b-31)&255)+45*b+77*((b-20)&255)+99*((b+11)&255)+128)>>8
                  if x and y < 479 else 0)
            q = 65535 if y == 0 else 0 if y == 1 else 600+(x+y)%7
            c = 0 if y < 2 else 0xc2 | int(4 <= x < 636 and 6 <= y < 476)
            struct.pack_into("<BBBBHB", raw, at, a, b, l, rr, q, c)
    cert = osr.CERT.pack(tick, 104, 1306, 1306, 623000, 600000, 1280, 1280, 606,
                         4, 2, 0xc000, 0, 0, 0, 0, 0, 0, 0, 646000)
    xyz = osr.xyz_reference(raw, PROFILE.coefficients)
    frame = osr.Frame(seq, 0, bytes(raw), xyz, cert)
    return osr.packets(frame, PROFILE), frame


@unittest.skipUnless(FULL, "pass --full for synthetic VGA")
class Raster(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.grid, cls.plan = mapping()
        cls.before, _ = synthetic(PREVIOUS, PRIOR_TICK, 11)
        cls.source, cls.frame = synthetic(0, TICK, 91)
        cls.side = r.encode(cls.source, PROFILE, 0)

    def proof(self, packets, side, **kw):
        return r.observe(packets, side, PROFILE, self.plan, previous_original=self.before,
                         previous_seq=PREVIOUS, **kw)

    def test_scalar_raw_xyz_and_wrap(self):
        for holes in ((1065,), tuple(range(441, 449))):
            packets = omit(self.source, *holes)
            result = self.proof(packets[::-1]+[packets[-1]], self.side[::-1], per_stripe=len(holes)>1)
            self.assertEqual((result.sequence, result.tick, result.recovered), (0, TICK, holes))
            self.assertEqual(result.original_unique, 1067-len(holes))
            self.assertEqual(result.raw_crc32, zlib.crc32(self.frame.raw))
            self.assertEqual(result.full_packet_sha256, sha256(b"".join(self.source)).hexdigest())
            self.assertEqual(result.image_sha256, sha256(self.frame.raw).hexdigest())
            self.assertEqual(result.xyz_sha256, sha256(self.frame.xyz).hexdigest())

    def test_every_interior_datagram(self):
        control = tuple(self.source)
        for i in range(1, 1066):
            # Any seven *other* stripes may be absent. Every byte, including
            # the protected original header, must equal the original source.
            packets = omit(self.source, i)
            candidate = r._solve(packets, [self.side[(i-1) % 8]], PROFILE, 0)
            self.assertEqual(candidate.recovered, (i,))
            self.assertEqual(candidate.data, control)

    def test_legacy_rejection_despite_self_consistent_side(self):
        # Even a sender that XORs corrupted content consistently cannot stand
        # in for the old frame CRC, certificate and independent projection.
        for index, pos, reason in ((45, 128, "frame_crc"), (1066, 64, "nearest"), (32, 39, "xyz")):
            broken = self.source.copy()
            broken[index] = toggle(broken[index], pos)
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                self.proof(omit(broken, 45), r.encode(broken, PROFILE, 0))

    def test_anchor_and_time_rejected(self):
        with self.assertRaisesRegex(ValueError, "source_anchor"):
            r.observe(omit(self.source, 88), self.side, PROFILE, self.plan,
                      previous_original=self.before[:-1], previous_seq=PREVIOUS)
        for tick, reason in ((PRIOR_TICK, "time_order"), (3000000, "capture_gap"),
                             (130450, "nonmonotonic_exposure"), (154750, "nonmonotonic_exposure")):
            delayed = self.source.copy()
            delayed[-1] = delayed[-1][:32]+struct.pack(">Q", tick)+delayed[-1][40:]
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                self.proof(omit(delayed, 88), r.encode(delayed, PROFILE, 0))

    def test_stale_eyes_and_wrong_clock_rejected(self):
        slow = self.source.copy()
        slow[-1] = slow[-1][:44]+struct.pack(">HH", 1800, 1800)+slow[-1][48:]
        with self.assertRaisesRegex(ValueError, "camera_line_clock"):
            self.proof(omit(slow, 88), r.encode(slow, PROFILE, 0))
        for salt, reason in ((11, "repeated_exposure"), (91, "repeated_eye")):
            stale, _ = synthetic(0, TICK, salt, right_salt=11)
            with self.assertRaisesRegex(ValueError, reason):
                self.proof(omit(stale, 88), r.encode(stale, PROFILE, 0))

    def test_interleaving_windows(self):
        for length in range(1, 10):
            rows = [r.opportunities(range(i, i+length)) for i in range(1, 1067-length)]
            self.assertEqual(len(rows), 1066-length)
            self.assertEqual(sum(x["one_per_stripe"] for x in rows), len(rows) if length <= 8 else 0)
            self.assertEqual(sum(x["contiguous_control"] for x in rows),
                             len(rows) if length == 1 else 7 if length == 2 else 0)

    @unittest.skipUnless(NATIVE, "pass --native to use installed, verified DLLs")
    def test_original_decoder_isolation(self):
        # Test-only peer and timestamps passed to a private, socketless decoder.
        # No session, publisher, delivery ticket, ACK or frame-rate ledger exists.
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"software/host_pc"))
        from geometry_v11.v19 import osr3_input as original
        from geometry_v11.quality import cloud_profile
        from geometry_v11 import scene, support_profile
        from geometry_v10 import metric_scene_v10 as mg
        import cv2
        import numpy as np
        cv2.setNumThreads(1)
        spec = cloud_profile.CloudWire(calib_id=CAL, epoch=99, constants=PROFILE.coefficients)
        key = sha256(self.grid).hexdigest()
        primary = original.Decoder(spec, self.grid, key)
        private = original.Decoder(spec, self.grid, key)
        self.assertEqual(bytes(self.plan), private.mapping.plan.tobytes())

        def ingest(decoder, data, t, expect):
            answer = None
            for i, packet in enumerate(data):
                f = decoder.push(packet, original.wire.SOURCE, t+i*(2592/125000000))
                if f is not None:
                    self.assertTrue(expect and i == osr.LAST and answer is None)
                    answer = f
            self.assertEqual(answer is not None, expect)
            return answer

        damaged = omit(self.source, 23)
        follow, _ = synthetic(1, TICK+642513, 123)
        ingest(primary, self.before, 2., True)
        ingest(primary, damaged, 2.024, False)
        self.assertEqual(primary.validated, 1)
        self.assertEqual(primary.remaining, 1)
        # The next genuine exposure abandons the old incomplete one. There
        # is no grace interval and no insertion of the repaired datagram.
        next_frame = ingest(primary, follow, 2.048, True)
        self.assertEqual((primary.validated, primary.generation, primary.counts["incomplete"]), (2, 1, 1))
        self.assertEqual((next_frame["frame_id"], primary.last_complete), (1, 1))
        self.assertIsNone(primary.current)
        self.assertEqual(primary.gaps.totals["bucket_1"], 1)
        def diagnostics():
            return primary.generation, dict(primary.counts), primary.last_stamp, dict(primary.gaps.totals)
        snapshot = diagnostics()
        answer = self.proof(damaged, self.side)
        candidate = r._solve(damaged, self.side, PROFILE, 0)
        self.assertEqual(candidate.data, tuple(self.source))
        ingest(private, self.before, 2., True)
        frame = ingest(private, candidate.data, 2.024, True)
        self.assertEqual(private.validated, 2)
        self.assertEqual(frame["raw"], self.frame.raw)
        self.assertEqual(frame["xyz8"], self.frame.xyz)
        # The first two image rows have only invalid and zero Q6. The first
        # legal XYZ probe is offset 9 of the 54th 24-pixel group.
        self.assertEqual(frame["xyz_count"], 12792-53)
        self.assertEqual(frame["crc32"], answer.raw_crc32)
        self.assertEqual(frame["certificate"]["tick"], answer.tick)
        q, c = frame["disp_q"], frame["conf"]
        self.assertEqual(support_profile.verify_support(q, c), 632*470)
        # Independent geometry primitives from CloudWire's own downstream
        # checker. No fake geometry, physical profile or admission object.
        p = dict(FB_MM_Q4=PROFILE.fb_q6, CX_INT=315, CY_INT=251, FX_INT=620, FY_INT=620)
        cert = frame["certificate"]
        self.assertEqual(mg.sectors(q, c, p), (cert["global_alert"], cert["sectors"]))
        admitted, _ = scene.admitted(np.where(scene.foreground(q, c)[0], q, np.uint16(0)))
        self.assertIsNone(mg.proposal(admitted, p))
        self.assertFalse(cert["found"])
        self.assertEqual(diagnostics(), snapshot)
        self.assertEqual((private.generation, private.counts["incomplete"]), (0, 0))
        self.assertEqual((primary.validated, primary.last_complete), (2, 1))


if __name__ == "__main__":
    unittest.main(argv=[x for x in sys.argv if x not in ("--full", "--native")])
