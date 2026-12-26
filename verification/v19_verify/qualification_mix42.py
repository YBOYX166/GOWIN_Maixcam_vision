"""Qualification of the E99 OSR3 + extended-gain profile. No board actions."""
import argparse
import json
from pathlib import Path
import re

from dev_roll import OUT, require
from dev_pixels import RESULTS, get, sha
import qualification as old
import qualification_dim42 as previous
import camera_policy as camera

BIT = Path("prj_tasks/pnr_1/generate_bitstream/contest_board_v9.sbit")


def signature(run):
    require(re.fullmatch(camera.PATTERN, run), "not a MIX42 project")
    import board19_mix42_gate as gate
    signed = gate.qualify(run)
    receipt = gate.home(gate.design.run_path(run))/"qualification.json"
    result = get(receipt)
    require(receipt.resolve(strict=True) == receipt and sha(receipt) == signed["receipt"]
            and result["sha"] == signed["sha"] and result["run"] == run == signed["run"]
            and signed["internal_pass"] is True and signed["adapter_checked"] is True
            and signed["offline_only"] is False and signed["verified_on_board"] is False
            and result["sta"]["internal_pass"] is True and result["sta"]["seed"] == 1
            and signed["bit"] == result["bit"] == BIT.as_posix(), "unqualified MIX42 image")
    for entry in signed, result:
        require(entry["firmware"] == camera.FIRMWARE and entry["protocol"] == "OSR3"
                and entry["version"] == 5 and entry["external_pass"] is None
                and entry["reused_exposures"] == 84 and entry["new_full_exposures"] == 0
                and all(entry[k] is False for k in ("screen_verified", "measurement_verified",
                        "physical", "programmed", "low_light_measured")), "wrong proof scope")
    return dict(signed, bit=str(OUT/run/BIT), inputs=result["inputs"])


def assemble(proof, optics, host):
    run = proof["run"]
    require(re.fullmatch(camera.PATTERN, run), "unexpected mixed candidate")
    root, bit = OUT/run, Path(proof["bit"])
    source = root/"assembly.json"
    checked = OUT/("board19_mix42_receipts_"+run[len("mix42_"):])
    receipt, seal = checked/"qualification.json", checked/"inputs.json"
    for p in root, bit, source, checked, receipt, seal:
        require(p.resolve(strict=True) == p, "redirected MIX42 station inputs")
    require(bit == root/BIT and sha(bit) == proof["sha"] and sha(receipt) == proof["receipt"]
            and sha(seal) == proof["inputs"], "changed image or evidence")
    q = get(receipt)
    a = get(source)
    require(q["inputs"] == proof["inputs"] and q["sha"] == proof["sha"] and q["source"] == sha(source)
            and q["bit"] == BIT.as_posix() and q["run"] == a["run"] == run
            and q["firmware"] == a["firmware"] == camera.FIRMWARE
            and q["protocol"] == a["receiver_mode"] == "OSR3" and q["version"] == a["version"] == 5
            and q["sta"]["internal_pass"] is True and q["external_pass"] is None
            and q["screen_verified"] is False and q["measurement_verified"] is False
            and q["low_light_measured"] is False and a["external_pass"] is None
            and a["seed"] == 1 and a["guard42"] is True and a["bank42"] is True and a["dim42"] is True
            and a["gain_q4"] == [248, 372] and a["max_exposure_q4"] == 15680
            and a["calibration_epoch"] == 99 and a["slot_ticks"] == 2592 and a["high_water"] == 26
            and a["packet_count"] == 1067 and a["samples"] == 288 and a["tail_samples"] == 192
            and a["raw_pixel_crc_stride"] == 7 and a["xyz_slots"] == 12792,
            "unexpected combination of gain, board, protocol or certificate")
    require(host["reader"]["native"]["variant"] == "ready3" and host["reader"]["native"]["mode"] == "iocp"
            and host["reader"]["transport"] == "OSR3", "MIX42 requires the OSR3 ingress")
    return dict(run=run, file=str(bit), sha=proof["sha"], receipt=proof["receipt"], inputs=proof["inputs"],
                transport="OSR3", calibration_parent=old.legacy.TIMINGS[old.legacy.V17], mode="sram_only",
                private=True, epoch=99, port=52010, sensor_class=42, pass_internal=True, external_pass=None,
                screen_verified=False, measurement_verified=False, grid=optics["grid"], wire_id=optics["wire_id"],
                profile=optics["profile"], assembly=sha(source), dim_camera=camera.mix_identity(),
                verifier=sha(Path(__file__)), host=host)


def preflight(run, bridge):
    host = camera.host_proof(run, bridge, replay=True)
    proof = signature(run)
    optics = old.legacy.locked(old.legacy.timing(old.legacy.V17), old.legacy.TIMINGS[old.legacy.V17])
    require(host == camera.host_proof(run, bridge, replay=False), "receiver changed during verification")
    return assemble(proof, optics, host)


def decode(name, full=False):
    require(re.fullmatch(old.NAME, name), "trial name")
    folder = RESULTS/name
    require(folder.resolve(strict=True) == folder, "invalid trial folder")
    path = folder/"verified.json"
    require(path.resolve(strict=True) == path, "redirected trial")
    scanned = get(path)
    run = scanned["run"]
    if not re.fullmatch(camera.PATTERN, run):
        require("mix42" not in run.lower(), "bad MIX42 name")
        return previous.decode(name, full=full)
    old.check_logs(folder, scanned)
    ip, mac = old.legacy.board.address()
    require(mac == old.legacy.receiver(ip), "wrong direct port")
    optics, geom, grid = old.legacy.camera(ip, mac)
    host = camera.host_proof(run, scanned["host"]["bridge"], replay=full)
    proof = signature(run) if full else dict(run=run, bit=scanned["file"], sha=scanned["sha"],
                                              receipt=scanned["receipt"], inputs=scanned["inputs"])
    require(assemble(proof, optics, host) == scanned == get(path), "scan, host or camera mismatch")
    binding = old.station_id(name, run, folder, scanned)
    binding.update(transport="OSR3", capture_class=42, scanner=sha(folder/"scan.log"),
                   programmer=sha(folder/"load.log"), host_bridge=host["bridge"], witness=host["witness"],
                   dim_camera=scanned["dim_camera"])
    require(camera.enabled(binding), "MIX42 extended setting unbound")
    return binding, geom, grid


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("bridge")
    args = parser.parse_args()
    print(json.dumps(preflight(args.run, args.bridge), separators=(",", ":")))
