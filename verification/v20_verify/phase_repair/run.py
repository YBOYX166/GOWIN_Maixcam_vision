"""Sequential, synthetic Icarus checks of the MODE2 sensor and DVP path."""
from argparse import ArgumentParser
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / ".sim_out/v20/phase_repair"
RTL = ROOT / "hardware/fpga_sys"
TOP = ROOT / "hardware/pds_board_vga64/contest_v20/integration/osh4_pg200_v20.v"
SENSOR = RTL / "hd_sensor_v20.v"
PHASE = RTL / "hd_phase_v20.v"
STAMP = RTL / "pair_timestamp_v6.v"
ROWS = RTL / "hd_dvp_rows_v20.v"
INGRESS = RTL / "hd_ingress_v20.v"
SUITE = Path(os.environ.get("PG200_OSS") or os.environ.get("OSS_CAD_SUITE")
             or "D:/cerc01/oss-cad-suite")
ENV = dict(os.environ, TEMP=str(OUT), TMP=str(OUT), TMPDIR=str(OUT))
if (SUITE / "bin").is_dir():
    ENV["PATH"] = os.pathsep.join([str(SUITE / "bin"), str(SUITE / "lib"), ENV["PATH"]])


def run(tool, *args):
    exe = shutil.which(tool, path=ENV["PATH"])
    if not exe:
        raise SystemExit(f"Missing {tool}. Set PG200_OSS or PATH.")
    result = subprocess.run([exe, *map(str, args)], cwd=OUT, env=ENV,
                            text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            timeout=180)
    if result.returncode:
        raise SystemExit(result.stdout.replace(str(ROOT), "."))
    return result.stdout


def bench(top, sources, params=(), verbose=False):
    opts = [f"-P{top}.{key}={val}" for key, val in params]
    target = OUT / (top + "".join(f"_{v}" for _, v in params) + ".vvp")
    print("Running", target.stem, flush=True)
    warnings = run("iverilog", "-g2012", "-Wall", "-Wno-timescale",
                   "-s", top, *opts, "-o", target, *sources)
    if warnings:
        raise SystemExit(warnings.replace(str(ROOT), "."))
    log = run("vvp", "-n", target, *(["+verbose"] if verbose else []))
    if "PASS " not in log:
        raise SystemExit("Missing test result")
    for row in log.splitlines():
        if row.startswith(("PASS ", "ISOLATED ")) or verbose and row.startswith("id="):
            print(row, flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=("legacy", "repair", "guards", "format"))
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    if OUT.resolve() != OUT:
        raise SystemExit("Unexpected output alias")
    OUT.mkdir(exist_ok=True, parents=True)
    if args.only in (None, "guards"):
        # Verify the existing Y8 generator can still specialize the sensor.
        # Check the exact replace-once markers without loading other projects.
        body = SENSOR.read_bytes()
        for marker in (b"RGB565", b"MODE>=0 && MODE<=2", b"RATE10=MODE==0 ? 864 : 944",
                       b"count>=2560", b"count!=2560"):
            if body.count(marker) != 1:
                raise SystemExit(f"Y8 source marker changed: {marker}")
        # Only check the top's parameter and named-port connections. Vendor
        # blocks, the data path and SCCB controller are intentionally absent.
        target = OUT / "tb_top_switch.vvp"
        run("iverilog", "-g2012", "-i", "-s", "tb_top_switch", "-o", target,
            HERE / "tb_top_switch.sv", TOP, SENSOR, PHASE, STAMP)
        switches = run("vvp", "-n", target)
        if not switches.startswith("PASS "):
            raise SystemExit("Top parameter check did not complete")
        print(switches.splitlines()[0], flush=True)
        print("PASS Y8 patch markers", flush=True)
        for mode in (0, 1, 2):
            bench("tb_hd_phase_v20", [HERE.parent / "core/tb_hd_phase_v20.sv", PHASE],
                  [("MODE", mode)])
    if args.only in (None, "format"):
        bench("tb_full_format", [HERE / "tb_full_format.sv", SENSOR])
    for name, fast in (("legacy", 0), ("repair", 1)):
        if args.only in (None, name):
            bench("tb_phase_path", [HERE / "tb_phase_path.sv", SENSOR, PHASE, STAMP, ROWS, INGRESS],
                  [("FAST", fast)], args.verbose)


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    main()
