"""Offline decoder for a single 24-byte C2 message. No port or file access."""
import argparse
import binascii
import json


def decode(packet):
    if len(packet) != 24 or packet[:2] != b"\xa5\x4d" or packet[21] != 0xc2:
        raise ValueError("expected a 24-byte A5 4D C2 record")
    if binascii.crc_hqx(packet[:22], 0xffff) != int.from_bytes(packet[22:], "little"):
        raise ValueError("bad C2 CRC")
    fields = int.from_bytes(packet[:22], "little")

    def bits(start, width):
        return (fields >> start) & ((1 << width) - 1)

    if bits(164, 3) != 1:
        raise ValueError("unknown C2 revision")

    def flags(value, labels):
        return [name for i, name in enumerate(labels.split()) if value & (1 << i)]

    def eye(pos, valid):
        if not valid:
            return None
        return dict(row=bits(pos+12, 10), bytes=bits(pos, 12),
                    previous_href=bits(pos+23, 1), href=bits(pos+22, 1),
                    reasons=flags(bits(pos+24, 8),
                        "vs_cuts_row vs_overlap height extra_row odd short excess full"))

    return dict(id=bits(16, 32), x=bits(112, 10), y=bits(122, 10),
                overrun=bool(bits(167, 1)),
                left=eye(48, bits(137, 1)), right=eye(80, bits(138, 1)),
                cause=flags(bits(132, 16),
                    "denied malformed new_pair timeout core lv rv le re lb rb left_id right_id sent retired drained"),
                core=flags(bits(148, 16),
                    "join_full join_empty join_eol join_luma done_id ref_id q_range queue_failed "
                    "drop_count raw_join axis q_ffff conf0 eol sof valid"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("hex", help="24 bytes hex, including little-endian CRC16")
    print(json.dumps(decode(bytes.fromhex(p.parse_args().hex)), indent=2))
