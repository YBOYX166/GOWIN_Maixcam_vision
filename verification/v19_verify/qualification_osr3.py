"""Host/bitstream binding for OSR3. Legacy receipts stay byte-for-byte locked.

This module does not open a socket, operate JTAG, or write any board state.
A sealed reader proof is always required in addition to the PDS and MAC gate.
"""
import argparse
import json
from pathlib import Path
import re

from dev_roll import OUT, ROOT, require, read
from dev_pixels import RESULTS, get, sha
from geometry_v11.v19 import osr3_live
import qualification as old

NEW = r"osr3_guard42_\d{8}_\d{6}_\d{6}_s[123]"
BRIDGE = r"osr3_host_\d{8}_\d{6}_\d{6}\.json"


def host_proof(run, bridge, *, replay):
    require(re.fullmatch(NEW, run) and re.fullmatch(BRIDGE, bridge), "OSR3 input names")
    from osr3_handoff import inspect
    receipt, signed_reader = inspect(bridge, replay=replay)
    require(receipt["committed"] == 1 and receipt["received"] == 1067
            and receipt["fcs"] == receipt["mac_frames"] == 1098 and receipt["checked_fast"] == 1065
            and receipt["raw_bytes"] == 2150400 and receipt["xyz_slots"] == 12792
            and receipt["rejected_partial"] == 2 and receipt["checked_partial"] == 2
            and receipt["skipped_frame_ids"] == 1 and receipt["payload_bytes"] == 1519408
            and receipt["physical"] is False and receipt["synthetic"] is True
            and receipt["reversed_complete"] is True and receipt["missing_one_refused"] is True
            and receipt["different_map_refused"] is True, "OSR3 ingress evidence")
    readers = osr3_live.versions("iocp", "OSR3")
    require(signed_reader == readers and readers["native"]["variant"] == "ready3"
            and receipt["program"] == sha(Path(__file__).with_name("osr3_bridge.py")),
            "OSR3 receiver changed")
    return dict(bridge=bridge, witness=sha(OUT/bridge), reader=readers,
                receiver=sha(Path(osr3_live.__file__)), gate=sha(Path(old.__file__)))


def signature(run):
    require(re.fullmatch(NEW, run), "OSR3 run")
    from board19_osr3_gate import qualify, home, design
    proof = qualify(run)
    record_path = home(design.run_path(run))/"qualification.json"
    record = get(record_path)
    require(sha(record_path) == proof["receipt"] and record["sha"] == proof["sha"]
            and record["run"] == run == proof["run"]
            and proof["firmware"] == "OSR3_GUARD42" and proof["protocol"] == "OSR3"
            and proof["internal_pass"] is True and proof["adapter_checked"] is True
            and proof["external_pass"] is None and proof["offline_only"] is False
            and proof["programmed"] is False and proof["verified_on_board"] is False
            and record["screen_verified"] is False and record["measurement_verified"] is False,
            "OSR3 qualification flags")
    return proof


def assemble(proof, optics, host):
    run = proof["run"]
    require(re.fullmatch(NEW, run), "OSR3 name")
    expected = OUT/run
    bit = Path(proof["bit"])
    require(expected.resolve(strict=True) == expected and bit.resolve(strict=True) == bit
            and bit.name == "contest_board_v9.sbit" and expected in bit.parents
            and re.fullmatch(r"[a-f0-9]{64}", proof["receipt"]) and sha(bit) == proof["sha"],
            "unexpected SRAM candidate")
    return dict(run=run, file=str(bit), sha=proof["sha"], receipt=proof["receipt"],
                transport="OSR3", calibration_parent=old.legacy.TIMINGS[old.legacy.V17],
                mode="sram_only", private=True, epoch=99, port=52010, sensor_class=42,
                pass_internal=True, external_pass=None, screen_verified=False,
                measurement_verified=False, grid=optics["grid"], wire_id=optics["wire_id"],
                profile=optics["profile"], assembly=sha(expected/"assembly.json"),
                verifier=sha(Path(__file__)), host=host)


def preflight(run, bridge):
    host = host_proof(run, bridge, replay=True)
    proof = signature(run)
    optics = old.legacy.locked(old.legacy.timing(old.legacy.V17), old.legacy.TIMINGS[old.legacy.V17])
    require(host == host_proof(run, bridge, replay=False), "OSR3 receiver changed during preflight")
    return assemble(proof, optics, host)


def decode(name, full=False):
    require(re.fullmatch(old.NAME, name), "trial name")
    folder = RESULTS/name
    require(folder.resolve(strict=True) == folder, "trial folder")
    w = get(folder/"verified.json")
    if not re.fullmatch(NEW, w["run"]):
        return old.decode(name, full=full)
    old.check_logs(folder, w)
    ip, mac = old.legacy.board.address()
    require(mac == old.legacy.receiver(ip), "wrong station port")
    optics, geom, grid = old.legacy.camera(ip, mac)
    proof = signature(w["run"]) if full else dict(run=w["run"], bit=w["file"], sha=w["sha"],
                                                 receipt=w["receipt"])
    host = host_proof(w["run"], w["host"]["bridge"], replay=full)
    require(assemble(proof, optics, host) == w, "OSR3 scan or file changed")
    item = old.station_id(name, w["run"], folder, w)
    item.update(transport=w["transport"], capture_class=42, scanner=sha(folder/"scan.log"),
                programmer=sha(folder/"load.log"), host_bridge=host["bridge"], witness=host["witness"])
    return item, geom, grid


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("bridge")
    args = parser.parse_args()
    print(json.dumps(preflight(args.run, args.bridge), separators=(",", ":")))
