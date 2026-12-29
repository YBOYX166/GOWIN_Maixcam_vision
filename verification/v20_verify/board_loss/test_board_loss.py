"""Synthetic headers and scalar UART rows only. No live modules or devices."""
from collections import Counter
from types import SimpleNamespace
import unittest

if __package__:
    from .loss_summary import COUNT, HEAD, MASK, SIZE, Headers, cut_columns, summarize
    from .watch_loss import _bind, _observe, _unchanged
else:
    from loss_summary import COUNT, HEAD, MASK, SIZE, Headers, cut_columns, summarize
    from watch_loss import _bind, _observe, _unchanged


def header(fid, i, **changes):
    fields = dict(tag=b"OSR3", fid=fid, ordinal=i, count=COUNT, width=640, height=480,
                  cal=7, epoch=99, skew=0, crc=11 if i == COUNT - 1 else 0,
                  flags=14 | (i == COUNT - 1), frac=6, stride=9, version=5)
    fields.update(changes)
    return HEAD.pack(*fields.values())


def pair(fid, lost=0, stale=0):
    return [fid, -80, 0, stale, lost, 0xa8, 0]


def add(udp, fid, ordinals=(0,)):
    for i in ordinals:
        udp.push(header(fid, i), SIZE, True)


def sample(ordinals=(0, 1), end=12):
    udp = Headers(7, 14)
    add(udp, 10, (998, 999))
    add(udp, 11, ordinals)
    add(udp, end)
    return udp


class LossTest(unittest.TestCase):
    def test_intersection_is_conditional_not_a_diagnosis(self):
        self.assertEqual(cut_columns([]), [])
        self.assertEqual(cut_columns([1, 2]), [])
        self.assertEqual(cut_columns([2]), [[0, 223], [576, 639]])
        self.assertEqual(cut_columns([10, 2]), [[576, 607]])
        self.assertEqual(cut_columns([COUNT - 1]), [[0, 0], [448, 639]])
        with self.assertRaises(ValueError):
            cut_columns([COUNT])

    def test_partition_and_silent_id(self):
        udp = Headers(7, 14)
        add(udp, 10, (340,))
        add(udp, 11, range(COUNT))
        add(udp, 12, (1, 2, 0, 2))
        # ID 13 absent at the UDP tap but published on both streams.
        add(udp, 14, (1, 3, COUNT - 1))
        add(udp, 15, (0, 2))
        add(udp, 16, (0, 1))
        add(udp, 17)
        ids = [10, 11, 13, 14, 15, 16, 17]
        r = summarize(udp, [pair(i, int(i >= 13)) for i in range(10, 18)], ids, ids)
        self.assertEqual(r["frames"], 6)
        self.assertEqual(r["excluded_udp_ids"], 2)
        self.assertEqual(r["shapes"], dict(complete=1, pure_prefix=2, missing_frame=1,
                                           holes_with_tail=1, holes_without_tail=1))
        self.assertEqual(r["outcomes"], dict(complete=1, board_abort_pattern=1, host_path_suspect=4))
        self.assertEqual(r["prefix_lengths"], {2: 1, 3: 1})
        self.assertEqual(r["board_prefix_lengths"], {3: 1})
        self.assertEqual(r["missing_slots"], dict(leading=1, internal=1064, trailing=3193,
                                                absent_frame_slots=1067))
        self.assertEqual(r["partial_frames_by_gap"], dict(leading=1, internal=2, trailing=3))
        self.assertEqual(r["witnesses"], dict(both=5, none=1))
        self.assertEqual(r["udp"]["duplicate_header"], 1)
        self.assertEqual(r["udp"]["reordered_ordinal"], 1)
        self.assertFalse(r["qualified"])

    def test_rollover_and_cross_id_reordering(self):
        udp = Headers(7, 14)
        for fid, i in ((MASK-1, 304), (MASK, 1), (0, 0), (MASK, 0), (1, 0)):
            add(udp, fid, (i,))
        ids = [MASK-1, 0, 1]
        rows = [pair(MASK, MASK, 65535), pair(0, 0, 65535), pair(1, 0, 0)]
        r = summarize(udp, rows, ids, ids)
        self.assertEqual(r["outcomes"], {"board_abort_pattern": 1, "unassigned": 1})
        self.assertEqual(r["a539_edges"], dict(lost_one=1, lost_flat=1, stale_changed=1))
        self.assertEqual(r["udp"]["backward_id_transitions"], 1)
        self.assertEqual(r["unassigned_reasons"], {"counter_ambiguity": 1})

    def test_incomplete_witness_and_counter_conflicts(self):
        edges = [10, 12]
        all_ids = [10, 11, 12]
        normal = [pair(11), pair(12, 1)]
        for rows, c, d, reason in (
                (normal, all_ids, edges, "one_witness"),
                (normal, all_ids, all_ids, "insufficient_or_contradictory"),
                (normal, [], [], "insufficient_or_contradictory"),
                (normal[:1], edges, edges, "missing_pair"),
                ([pair(11), pair(13, 1)], edges, edges, "missing_pair"),
                ([pair(11, 8), pair(12, 1)], edges, edges, "counter_ambiguity"),
                ([pair(11), pair(12, 2)], edges, edges, "counter_ambiguity"),
                ([pair(11), pair(12)], edges, edges, "insufficient_or_contradictory"),
                (normal[::-1], edges, edges, "uart_integrity"),
                (normal * 2, edges, edges, "uart_integrity"),
                (normal + [pair(12, 3)], edges, edges, "uart_integrity"),
                (normal, edges, edges[::-1], "uart_integrity"),
                (normal, [10, 10, 12], edges, "uart_integrity")):
            with self.subTest(rows=rows, c=c, d=d):
                r = summarize(sample(), rows, c, d)
                self.assertEqual(r["unassigned_reasons"], {reason: 1})
        for ordinals in ((), (1,), (0, 2), (0, COUNT-1), range(COUNT)):
            r = summarize(sample(ordinals), normal, edges, edges)
            self.assertEqual(r["outcomes"], {"unassigned": 1})
        self.assertEqual(summarize(sample(), normal, edges, edges, {"bad_crc": 1})["outcomes"],
                         {"unassigned": 1})

    def test_bad_identity_or_ambiguous_a539(self):
        ids = [10, 12]
        for at, value, reason in ((1, 450001, "pair_health"), (2, -1, "skew_mismatch"),
                                  (5, 8, "pair_health"), (6, 1, "pair_health")):
            row = pair(11)
            row[at] = value
            r = summarize(sample(), [row, pair(12, 1)], ids, ids)
            self.assertEqual(r["unassigned_reasons"], {reason: 1})
        for row in (pair(11, MASK+1), pair(-1), pair(11, 0, 65536), pair(11)[:-1], pair(True)):
            with self.assertRaises(ValueError):
                summarize(sample(), [row], ids, ids)

    def test_tainted_headers_never_convert_to_loss(self):
        for patch in (dict(tag=b"OSC9"), dict(ordinal=COUNT), dict(count=1066),
                      dict(width=641), dict(height=479), dict(cal=6), dict(epoch=98),
                      dict(skew=2), dict(skew=1), dict(crc=9), dict(flags=15),
                      dict(flags=30), dict(frac=7), dict(stride=8), dict(version=4)):
            with self.subTest(patch=patch):
                udp = sample()
                udp.push(header(11, 0, **patch), SIZE, True)
                r = summarize(udp, [pair(11), pair(12, 1)], [10, 12], [10, 12])
                self.assertEqual(r["shapes"], {"conflict": 1})
                self.assertEqual(r["unassigned_reasons"], {"udp_identity": 1})
        for patch in (dict(flags=14), dict(crc=12)):
            udp = sample((COUNT-1,))
            udp.push(header(11, COUNT-1, **patch), SIZE, True)
            self.assertEqual(summarize(udp, [], [], [])["shapes"], {"conflict": 1})
        udp = sample()
        udp.push(header(11, 2), SIZE - 1, True)
        self.assertEqual(summarize(udp, [], [], [])["shapes"], {"conflict": 1})

    def test_empty_bounds_and_foreign_source(self):
        udp = Headers(7, 14)
        udp.push(header(10, 0), SIZE, False)
        self.assertEqual(summarize(udp, [], [], [])["frames"], 0)
        add(udp, 10)
        add(udp, 11)
        self.assertEqual(summarize(udp, [], [], [])["frames"], 0)
        add(udp, 12)
        udp.push(b"", 0, True)
        self.assertEqual(summarize(udp, [], [], [])["unassigned_reasons"], {"udp_identity": 1})
        add(udp, 9)
        self.assertEqual(summarize(udp, [], [], [])["frames"], 1)
        with self.assertRaises(ValueError):
            add(udp, 1 << 30)

    def test_complete_reversed_ordinals_and_swapped_profile(self):
        udp = Headers(7, 30)
        for fid, positions in ((10, [0]), (11, reversed(range(COUNT))), (12, [0])):
            for i in positions:
                udp.push(header(fid, i, flags=30 | (i == COUNT - 1), crc=0), SIZE, True)
        r = summarize(udp, [pair(11), pair(12)], [11], [11])
        self.assertEqual(r["outcomes"], {"complete": 1})
        self.assertEqual(r["udp"]["reordered_ordinal"], COUNT - 1)

    def test_single_missing_slot_at_every_position(self):
        # Construct a full synthetic record once, then remove each ordinal.
        udp = sample(range(COUNT))
        full = udp.frames[11].bits
        for i in range(COUNT):
            udp.frames[11].bits = full ^ (1 << i)
            r = summarize(udp, [pair(11), pair(12)], [11], [11])
            name = "leading" if i == 0 else "trailing" if i == COUNT - 1 else "internal"
            self.assertEqual(r["missing_slots"], {name: 1})
            self.assertEqual(r["shapes"], {"pure_prefix" if i == COUNT-1 else "holes_with_tail": 1})
            self.assertEqual(r["outcomes"], {"host_path_suspect": 1})

    def test_bad_profile_and_no_udp_at_all(self):
        for cal, flags in ((True, 14), (0, 14), (MASK + 1, 14), (7, 15), (7, 30.0)):
            with self.assertRaises(ValueError):
                Headers(cal, flags)
        r = summarize(Headers(7, 14), [pair(10), pair(11), pair(12)], [10, 11, 12], [10, 11, 12])
        self.assertEqual(r["scope"], "insufficient_window")
        self.assertEqual(r["outcomes"], {})

    def test_fake_receiver_clears_buffer_even_on_error(self):
        class FakeSocket:
            def settimeout(self, interval):
                self.interval = interval

            def recvfrom_into(self, scratch):
                self.buf = scratch
                scratch[:32] = header(11, 1)
                scratch[128] = 122
                if self.fail:
                    raise OSError()
                return SIZE, "synthetic"

        for fail in (False, True):
            sock = FakeSocket()
            sock.fail = fail
            clock = iter(range(4)).__next__
            udp = Headers(7, 14)
            if fail:
                with self.assertRaises(OSError):
                    _observe(sock, "synthetic", udp, 2, clock)
            else:
                _observe(sock, "synthetic", udp, 2, clock)
                self.assertEqual(udp.counts, Counter(unique_header=1))
            self.assertFalse(any(sock.buf))

    def test_synthetic_selection(self):
        record = dict(transport="OSR3", wired="w", run="r", proof="p", witness="v",
                      summary="s", bridge="b")
        binding = dict(record, host_bridge="b", receive_proof="s", epoch=99,
                       capture_class=42, wire_id=7)
        profile = SimpleNamespace(calib_id=7, width=640, height=480, epoch=99, flags=14)
        cam = SimpleNamespace(capture_class=42, wire=profile)
        wire = SimpleNamespace(SOURCE=("synthetic", 52010), HEAD=HEAD)
        calls = []
        sel = SimpleNamespace(selected=lambda: dict(record), current_trial=calls.append,
                              session=lambda _: (binding, cam, None))
        active = _bind(sel, wire)[0]
        self.assertEqual(calls, [record, record])
        for key in ("run", "wired", "host_bridge", "witness", "receive_proof", "wire_id",
                    "transport", "epoch", "capture_class"):
            old, binding[key] = binding[key], None
            with self.assertRaises(ValueError):
                _bind(sel, wire)
            binding[key] = old
        record["proof"] = "changed"
        with self.assertRaises(ValueError):
            _unchanged(sel, active)


if __name__ == "__main__":
    unittest.main()
