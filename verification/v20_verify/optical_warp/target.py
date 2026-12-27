"""Build a diagnostic-only HD path, locked to a reviewed synthetic warp32.

No photo, field capture, device, or physical calibration is accepted.
Never modify another test's sources, model, or output directory.
"""
import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import sys
from zlib import crc32

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "core"), str(HERE.parent / "calibration")]
import chain
import run as core
from run import sha, write, require

OUT = core.ROOT / ".sim_out/v20/optical_warp"
CALIB = core.ROOT / ".sim_out/v20/geometry/calibration"
SEAL = "327bf2ee86629d92218ef904fe0b32c2d3e5a68509fdefb12576d4a4e38cc344"
GRID = "60dd49d818ddfdf10eae17a9a96d5b7bb77a9e6aa269fed5ede361ead89d847c"
CAMERA = "7ec07cdaf46827bc72bf9d3e1c659f7a59b063687f789cc9e5cda52651ccc7e7"
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"


def fingerprint(p):
    return sha(p.read_bytes())


def where(name):
    require(re.fullmatch(r"[a-z][a-z0-9_]{0,28}", name), "trial name")
    dest = OUT / name
    require(dest.resolve() == dest, "redirected")
    return dest


def text(data):
    return json.dumps(data, allow_nan=False, indent=2, sort_keys=True) + "\n"


def read(p):
    require(p.is_file() and p.resolve() == p and p.stat().st_size < 262144, "invalid metadata")
    return json.loads(p.read_bytes())


def room():
    # Call immediately before a compilation or simulation. Single job only.
    import subprocess
    cmd = """$ErrorActionPreference='Stop'
if(Get-Process -Name pds_shell -ErrorAction SilentlyContinue){throw 'PDS in use'}
$os=Get-CimInstance Win32_OperatingSystem
if($os.FreeVirtualMemory -le 5MB -or $os.FreePhysicalMemory -le 2MB){throw 'memory busy'}
if((Get-PSDrive D).Free -lt 3GB){throw 'disk'}
Write-Output $os.FreePhysicalMemory"""
    out = subprocess.check_output(["powershell.exe", "-NoProfile", "-Command", cmd],
                                  creationflags=subprocess.CREATE_NO_WINDOW)
    return int(out.strip())


@dataclass(frozen=True)
class Bundle:
    batch: str
    seal: str
    optics: dict
    hardware: dict
    grid: bytes

    def params(self):
        return dict(**self.hardware, IDLE_LIMIT=16384, GRID_ID=0x06000001, GRID_EPOCH=1)

    def tag(self):
        return dict(batch=self.batch, seal=self.seal, grid=sha(self.grid),
                    diagnostic=True, synthetic=True, physical=False,
                    parameters=self.params())


def reference(batch="analytic02", seal=SEAL):
    require(re.fullmatch(r"analytic[0-9]{2,5}", batch), "synthetic fixtures only")
    folder = CALIB / batch
    review = folder / "review.json"
    data = read(review)
    require(fingerprint(review) == seal and (batch != "analytic02" or seal == SEAL),
            "unexpected calibration receipt")
    row = data["candidate"]
    require(data["physical_review"] is False and data["verified_metric"] is False and
            row["simulated"] is True and row["registered"] is False and row["calib_id"] == 0
            and row["run"] == batch and row["reserved_poses"] == [5,10,15,20],
            "synthetic review required")
    p = folder / "candidate_q4_le.bin"
    require(p.resolve() == p and p.stat().st_size == 29808, "grid path")
    grid = p.read_bytes()
    require(sha(grid) == GRID == row["warp"]["grid_sha256"], "different optical fixture")
    hw = row["hardware"]
    require(hw == dict(FX_INT=1143, FY_INT=1143, CX_INT=640, CY_INT=360, FB_MM_Q6=2224063,
                       GRID_CRC=crc32(grid), BUF_ROWS=32, LOOKAHEAD_Y=12, LOOKBACK_Y=12),
            "wrong staging parameters")
    body = (HERE.parent / "calibration/scenes.py").read_bytes()
    require(CAMERA in (sha(body), sha(core.crlf(body)), sha(body.replace(b"\r\n", b"\n"))),
            "optical fixture changed")
    return Bundle(batch, seal, row["optics"], hw, grid)


def inputs():
    sources = chain.files("fast32")
    names = set(core.select_sources()) | {"hd_grid_guard_v20.v"}
    require(len(names) == 25 and b"hd_grid_guard_v20 #" in sources["stereo_vision_top.v"],
            "missing warp32 guard")
    return {k: sources[k] for k in sorted(names)}


def model(label):
    path = where(label)
    desc = read(path / "calibration.json")
    ref = reference(desc["batch"], desc["seal"])
    require(desc == ref.tag(), "modified calibration")
    sources = read(path / "sources.json")
    require(sources["synthetic"] is True and sources["physical"] is False and
            sources["top"] == core.TOP and sources["parameters"] == ref.params() and
            sources["sources"] == {k: sha(v) for k, v in inputs().items()} ==
            {p.name: fingerprint(p) for p in (path/"src").iterdir()}, "RTL profile drift")
    objects = read(path / "model.json")
    require(objects and not any(Path(n).name != n or not n.endswith(".o") for n in objects) and
            objects == {p.name: fingerprint(p) for p in (path/"obj").glob("*.o")},
            "changed model")
    return ref, path, objects


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("name")
    ap.add_argument("--batch", default="analytic02")
    ap.add_argument("--seal", default=SEAL)
    args = ap.parse_args()
    ref = reference(args.batch, args.seal)
    dest = where(args.name)
    files = inputs()
    print("available KiB", room(), flush=True)
    dest.mkdir(parents=True)
    write(dest / "calibration.json", text(ref.tag()))
    core.build(dest, files=files, parameters=ref.params())
    require(model(args.name)[0] == ref, "build verification")
    print("PASS synthetic-only warp32, 25 sources", fingerprint(dest / "model.json"))
