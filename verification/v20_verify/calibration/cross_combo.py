"""Replay the other team's synthetic GMII RAW_ONLY dump, without an adapter."""
from hashlib import sha256
import json
import sys

from scenes import ROOT, cv2, wire, obs
sys.path.insert(0, str(ROOT / "verification/v20_verify"))
from fixture import batches
from geometry_v11.v20 import wire_native
from geometry_v11.v20.calibration import field


def main():
    cv2.setNumThreads(1)
    root = ROOT / ".sim_out/v20/combo"
    stamp = json.loads((root/"raw.json").read_bytes())
    obs.need(stamp["physical"] is False and stamp["case"] == "raw" and
             stamp["packets"] == [0, 40320], "synthetic_raw_only")
    ack = field.codec().reply((root / "raw.uart").read_bytes())
    binding = wire.RawProfile(0, 1, 0xda123456, False, ("192.0.2.1", 52010))
    field.check_status(ack, binding)
    obs.need(ack["session_id"] == binding.session_id and ack["accepted"] and
             ack["op"] == "raw" and ack["busy"], "control_ack")
    digest = sha256()

    def traffic():
        with (root/"raw.gmii").open("rb") as stream:
            while row := stream.read(1402):
                digest.update(row)
                yield row[50:1398]

    decoder = wire_native.Decoder(binding, timeout=1.)
    raw = [p for batch, n in batches(traffic()) for p in decoder.batch(batch, n)]
    obs.need(digest.hexdigest() == stamp["wire_sha256"] and len(raw) == 8 and
             list(p.tick for p in raw) == stamp["starts_27"] and
             set(decoder.counts) <= {"raw", "fast_packets"}, "incomplete_raw_gmii")
    obs.need(all(abs((b.tick-a.tick)/obs.PERIODS[0]-1.) < .001 for a,b in zip(raw, raw[1:])),
             "sensor_period")
    try:
        obs.consume_raw(raw, binding)
    except ValueError as exc:
        obs.need(str(exc) == "no_complete_9x6", "incorrect_texture_rejection")
    else:
        raise AssertionError("accepted random texture as a calibration")
    error = wire_native.Decoder(binding)
    sample = bytearray(next(traffic()))
    sample[90] ^= 1
    obs.need(error.push(sample, binding.peer, 1.) is None and error.counts["packet_crc"] == 1,
             "bad_crc_accepted")
    print("PASS", stamp["wire_sha256"], dict(decoder.counts), "no_complete_9x6", "CRC rejected")


if __name__ == "__main__":
    main()
