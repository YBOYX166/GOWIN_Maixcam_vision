"""Verify DIM42 opt-in SRAM and camera evidence without touching the JTAG cable."""
import argparse
import json
import re
from pathlib import Path

from dev_roll import require, OUT
from dev_pixels import RESULTS, get, sha
import qualification as old
import qualification_osr3 as prior
import dim_receiver as dim


def signature(run):
    require(re.fullmatch(dim.PATTERN, run), "DIM42 build name")
    import board19_dim42_gate as gate
    p = gate.qualify(run)
    require(p["run"] == run and p["firmware"] == "OSR2_DIM42" and p["protocol"] == "OSR2"
            and p["version"] == 4 and p["adapter_checked"] is True
            and p["internal_pass"] is True and p["external_pass"] is None
            and p["offline_only"] is False and p["programmed"] is False
            and p["verified_on_board"] is False and p["reused_exposures"] == 84
            and p["new_full_exposures"] == 0 and p["screen_verified"] is False
            and p["measurement_verified"] is False and p["low_light_measured"] is False,
            "DIM42 verification flags or scope")
    # The offline report is portable. Resolve its fixed relative path only
    # under the run that issued it. The scanner accepts an absolute path.
    require(p["bit"] == gate.base.BIT.as_posix(), "unexpected relative bitstream path")
    return dict(p, bit=str(gate.design.run_path(run)/gate.base.BIT))


def assemble(proof, optics):
    run = proof["run"]
    require(re.fullmatch(dim.PATTERN, run), "unexpected camera trial")
    expected = OUT/run
    bit = Path(proof["bit"])
    require(expected.resolve(strict=True) == expected and bit.resolve(strict=True) == bit
            and bit == expected/"prj_tasks/pnr_1/generate_bitstream/contest_board_v9.sbit"
            and re.fullmatch(r"[a-f0-9]{64}", proof["receipt"])
            and sha(bit) == proof["sha"], "DIM42 private bitstream")
    path = expected/"assembly.json"
    require(path.resolve(strict=True) == path, "redirected assembly")
    data = get(path)
    require(data["run"] == run and data["firmware"] == "OSR2_DIM42" and data["guard42"] is True
            and data["gain_q4"] == [248, 372] and data["max_exposure_q4"] == 15680
            and data["receiver_mode"] == "OSR2" and data["version"] == 4
            and data["calibration_epoch"] == 99 and data["xyz_slots"] == 12792
            and data["packet_count"] == 1280 and data["external_pass"] is None,
            "unexpected camera policy or wire format")
    return dict(run=run, file=str(bit), sha=proof["sha"], receipt=proof["receipt"],
                transport="OSR2", calibration_parent=old.legacy.TIMINGS[old.legacy.V17],
                mode="sram_only", private=True, epoch=99, port=52010, sensor_class=42,
                pass_internal=True, external_pass=None, screen_verified=False,
                measurement_verified=False, grid=optics["grid"], wire_id=optics["wire_id"],
                profile=optics["profile"], assembly=sha(path), dim_camera=dim.identity(),
                verifier=sha(Path(__file__)), legacy=sha(Path(old.__file__)))


def preflight(run):
    proof = signature(run)
    optics = old.legacy.locked(old.legacy.timing(old.legacy.V17), old.legacy.TIMINGS[old.legacy.V17])
    return assemble(proof, optics)


def decode(name, full=False):
    require(re.fullmatch(old.NAME, name), "trial name")
    folder = RESULTS/name
    require(folder.resolve(strict=True) == folder, "trial folder")
    w = get(folder/"verified.json")
    if not re.fullmatch(dim.PATTERN, w["run"]):
        require("dim_camera" not in w and not w["run"].startswith("dim42"), "mixed camera binding")
        return prior.decode(name, full=full)
    old.check_logs(folder, w)
    ip, mac = old.legacy.board.address()
    require(mac == old.legacy.receiver(ip), "wrong direct port")
    optics, geom, grid = old.legacy.camera(ip, mac)
    proof = signature(w["run"]) if full else dict(run=w["run"], bit=w["file"], sha=w["sha"],
                                                 receipt=w["receipt"])
    require(assemble(proof, optics) == w, "DIM42 scan, build or camera binding changed")
    binding = old.station_id(name, w["run"], folder, w)
    binding.update(transport=w["transport"], capture_class=w["sensor_class"],
                   scanner=sha(folder/"scan.log"), programmer=sha(folder/"load.log"),
                   dim_camera=w["dim_camera"])
    require(dim.enabled(binding), "missing camera support")
    return binding, geom, grid


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run")
    print(json.dumps(preflight(cli.parse_args().run), separators=(",", ":")))
