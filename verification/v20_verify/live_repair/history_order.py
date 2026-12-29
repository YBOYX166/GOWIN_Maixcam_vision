"""Sender-order experiment for one OHX1 frame. No image or device access.

Transpose six 33-packet stripes at a time. The ordinal inside each packet
still identifies its original stripe and position. This is an index model,
not a claim about DDR scheduling, the live sender or measured packet loss.
"""
from itertools import islice
import json
from struct import Struct


WIDTH, STRIPES, LANES = 33, 60, 6
TILE = LANES * WIDTH
TOTAL = STRIPES * WIDTH
_HEADER = Struct(">4sIHH")


def _transpose(i, rows, columns):
    if not 0 <= i < TOTAL:
        raise ValueError("outside_frame")
    group, offset = divmod(i, TILE)
    column, row = divmod(offset, rows)
    return group*TILE + row*columns + column


def ordinal(position):
    """Original packet ID at a given zero-based transmission position."""
    return _transpose(position, LANES, WIDTH)


def position(packet_id):
    return _transpose(packet_id, WIDTH, LANES)


def transmit(packets):
    """Take a canonical frame, yield the exact same immutable packet objects.

    Only the frame and index order are checked here. The normal receiver
    still owns all binding, CRC, duplicate, tail and publication checks.
    """
    source = iter(packets)
    seq = None
    for base in range(0, TOTAL, TILE):
        block = tuple(islice(source, TILE))
        if len(block) != TILE:
            raise ValueError("short_tile")
        for expected, packet in enumerate(block, base):
            if type(packet) is not bytes or len(packet) != 1348:
                raise ValueError("packet_layout")
            tag, current, i, size = _HEADER.unpack_from(packet)
            if seq is None:
                seq = current
            if (tag, current, i, size) != (b"OHX1", seq, expected, TOTAL):
                raise ValueError("wrong_frame_or_order")
        for index in range(TILE):
            yield block[ordinal(index)]
        del block
    if tuple(islice(source, 1)):
        raise ValueError("extra_packet")


def failures(length, *, interleaved=True, cross_frame=False):
    """Enumerate every burst start, counting twice-hit stripes as failures."""
    if not 1 <= length <= WIDTH:
        raise ValueError("burst_length")
    stripes = [(ordinal(i) if interleaved else i)//WIDTH for i in range(TOTAL)]
    if cross_frame:
        stripes.extend([STRIPES+s for s in stripes[:length-1]])
    windows = len(stripes)-length+1
    bad = sum(len(set(stripes[i:i+length])) < length for i in range(windows))
    return dict(windows=windows, unrecoverable=bad)


def mixed_bound(length):
    """At most 2 saved credits, phase <= 8, one OHX1 credit per 9 LIVE.

    For h history packets in length consecutive *wire* packets:
      h <= 2 + floor((8 + length - h)/9).
    For length lost LIVE alone, include all history inserted between them.
    Parity consumes time but earns no credit. Reset can only reduce credit.
    """
    if length < 1:
        raise ValueError("burst_length")
    return dict(wire_window_ohx1_max=min(length, (18+8+length)//10),
                live_window_ohx1_max=2+(8+length)//9)


def summary():
    return dict(index_model_only=True, device=False, packets=TOTAL, stripes=STRIPES,
                interleaved_stripes=LANES, tile_packets=TILE,
                tile_udp_bytes=TILE*1348,
                tail_positions=[position(i) for i in (TOTAL-2, TOTAL-1)],
                canonical_two=failures(2, interleaved=False),
                transposed={n: failures(n) for n in range(1, LANES+2)},
                including_next_frame={n: failures(n, cross_frame=True)
                                      for n in range(1, LANES+2)},
                mixed_30=mixed_bound(30),
                assumes="one sender-order burst, no other losses, 2 saved credits, "
                        "one credit per 9 original LIVE, no credits for parity")


if __name__ == "__main__":
    print(json.dumps(summary(), indent=2))
