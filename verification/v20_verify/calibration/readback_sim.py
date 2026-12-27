"""Simulated OHG4 parity on a previously frozen optical grid. No device or sockets."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from zlib import crc32

from rtl_check import FILES, HERE, ROOT, SUITE, review, warp, obs, storage
from geometry_v11.v20.calibration import field, inspect_candidate
from calibration_pack_v9 import grid_datagrams

MODULE = "tb_grid_readback"
INT = ROOT / "hardware/pds_board_vga64/contest_v20/integration"
RTL = (HERE / (MODULE+".sv"), *FILES[1:5], INT/"osh4_grid_boot_v20.v", INT/"osh4_control_v20.v")


def hashes():
    return {p.name: sha256(p.read_bytes()).hexdigest() for p in
            (*RTL, HERE / "readback_sim.py", ROOT / "verification/v20_verify/combo/command.py")}


def simulate(directory, payload, crc, reject):
    env = dict(os.environ, PATH=os.pathsep.join([str(SUITE/"lib"), str(SUITE/"bin"),
                                                 os.environ["PATH"]]))
    with TemporaryDirectory(dir=directory) as transient:
        work = Path(transient)
        packets = b"".join(grid_datagrams(payload, 1))
        (work / "rom.bin").write_bytes(packets)
        (work / "request.bin").write_bytes(field.codec().grid_request())
        subprocess.run([SUITE/"bin/iverilog.exe", "-g2012", "-o", "status.vvp",
                        f"-DCAL_CRC=32'h{crc:08x}", f"-DREJECT=1'b{int(reject)}",
                        "-s", MODULE, *RTL], cwd=work, env=env, check=True, timeout=30)
        result = subprocess.run([SUITE/"bin/vvp.exe", "status.vvp"], cwd=work, env=env,
                                timeout=60, stderr=subprocess.STDOUT, stdout=subprocess.PIPE,
                                text=True)
        print(result.stdout, flush=True)
        obs.need(result.returncode == 0 and result.stdout.startswith("PASS"), "status_rtl")
        response = (work / "reply.bin").read_bytes()
    report = field.codec().grid_reply(response)
    expected = dict(profile="candidate", installed=not reject, fault=reject,
                    sensor_mode=0, swap=False, cfg_epoch=1, calib_id=0, build_id=0xd1a62001,
                    source_ip="192.0.2.1", port=52010, measured_crc32=crc32(payload),
                    node_bytes=warp.NODE_BYTES)
    obs.need(all(report[k] == v for k,v in expected.items()) and
             (reject or report["acked_chunks"] == 30), "readback_mismatch")
    return report, response


def main(run, seal):
    receipt = review.read(run)
    candidate = json.loads(receipt.body)["candidate"]
    obs.need(receipt.digest == seal and candidate["simulated"] is True and
             candidate["warp"]["grid_sha256"] == sha256(receipt.grid).hexdigest() and
             candidate["hardware"]["GRID_CRC"] == crc32(receipt.grid), "synthetic_grid")
    before = hashes()
    target = storage.folder(run)
    good = receipt.grid
    changed = bytes([good[0]^1]) + good[1:]
    outside = good[:-2] + (720*16 + 192).to_bytes(2, "little")
    results = {}
    # Rebuild the CRC16 on each packet in both negative tests. The last
    # node case even gets a fresh, matching full-table CRC32.
    for label, payload, crc in (("ok", good, crc32(good)),
                                ("wrong_crc", changed, crc32(good)),
                                ("past_last_row", outside, crc32(outside))):
        report, reply = simulate(target, payload, crc, label!="ok")
        results[label] = dict(expected_crc=crc, status=report, bytes_hex=reply.hex())
        if label == "ok":
            try:
                inspect_candidate(receipt, reply, expected_build_id=0xd1a62001,
                                  expected_epoch=1, review_sha256=seal)
            except ValueError as exc:
                obs.need(str(exc) == "invalid_physical_candidate", "simulated_profile_rejection")
            else:
                raise AssertionError("synthetic calibration accepted")
    obs.need(hashes() == before, "readback_sources_changed")
    body = obs.json_bytes(dict(review=seal, results=results, source=before, simulated=True,
                               registered=False, board=False))
    with (target / "readback.json").open("xb") as f:
        f.write(body)
    print("readback_sha256", sha256(body).hexdigest())


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("seal")
    main(**vars(parser.parse_args()))
