"""Single synthetic warp32 through the actual loader, banks, scheduler and remappers."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import tempfile

from check_sim import scenes, review, warp, np, obs, storage, stock, ROOT

HERE = Path(__file__).resolve().parent
SYS = ROOT / "hardware/fpga_sys"
CORE = ROOT / "hardware/fpga_core"
SUITE = Path(os.environ.get("OSS_CAD_SUITE", "D:/cerc01/oss-cad-suite"))
TARGET = "tb_warp32_receipt"
FILES = (HERE / (TARGET+".sv"), SYS/"crc16_ccitt.v", SYS/"udp_packet_framer.v",
         SYS/"grid_commit_v9.v", SYS/"hd_grid_guard_v20.v", SYS/"remap_scheduler_v6.v",
         CORE/"grid_lut_interp.v", CORE/"remap_bilinear.v")


def vectors(work, payload):
    grid, _ = warp.parse(payload)
    (work / "packets.bin").write_bytes(b"".join(warp.datagrams(payload, 1)))
    x = np.arange(1280, dtype="i4")
    y = np.arange(720, dtype="i4")[:, None]
    raster = ((x*37 + y*17 + (x^y)*5 + 31) & 255).astype("u1")
    xy = np.empty((720, 1280, 4), ">i2")
    values = np.zeros((720, 1280, 3), "u1")
    for eye, raw in enumerate((raster, ~raster)):
        px, py = stock.lut_grid_to_pixel_coords_q4(grid[:, :, eye], 1280, 720)
        xy[..., eye*2] = px
        xy[..., eye*2+1] = py
        values[..., 1+eye] = stock.remap_bilinear_fixed(raw, px, py)
        ok = (px >= 0) & (py >= 0) & (px < 1279*16) & (py < 719*16)
        values[..., 0] |= ok.astype("u1") << eye
    xy.tofile(work / "xy.bin")
    values.tofile(work / "luma.bin")


def hashes():
    return {p.name: sha256(p.read_bytes()).hexdigest() for p in FILES + (Path(__file__),)}


def main(run, seal):
    receipt = review.read(run)
    data = json.loads(receipt.body)["candidate"]
    obs.need(data["simulated"] is True and receipt.digest == seal and
             sha256(receipt.grid).hexdigest() == data["warp"]["grid_sha256"], "review_digest")
    env = dict(os.environ, PATH=os.pathsep.join([str(SUITE/"lib"), str(SUITE/"bin"),
                                                  os.environ["PATH"]]))
    before = hashes()
    directory = storage.folder(run)
    with tempfile.TemporaryDirectory(dir=directory) as transient:
        work = Path(transient)
        crc = data["hardware"]["GRID_CRC"]
        subprocess.run([SUITE/"bin/iverilog.exe", "-g2012", "-o", "cal.vvp",
                        f"-DCAL_CRC=32'h{crc:08x}", "-s", TARGET, *FILES],
                       cwd=work, env=env, check=True, timeout=30)
        vectors(work, receipt.grid)
        result = subprocess.run([SUITE/"bin/vvp.exe", "cal.vvp"], cwd=work, env=env, timeout=240,
                                stderr=subprocess.STDOUT, stdout=subprocess.PIPE, text=True)
        print(result.stdout, flush=True)
        obs.need(result.returncode == 0 and result.stdout.startswith("PASS chunks=30 commits=1")
                 and hashes() == before, "RTL warp mismatch")
    body = obs.json_bytes(dict(review=seal, result=result.stdout.splitlines()[0], source=before,
                               synthetic=True, full_system=False))
    with (directory / "rtl.json").open("xb") as file:
        file.write(body)
    print("rtl_sha256", sha256(body).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("seal")
    main(**vars(parser.parse_args()))
