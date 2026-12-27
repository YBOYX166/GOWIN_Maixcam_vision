"""Stage the signed 23 HD sources from the checkout. Synthetic RTL only."""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / ".sim_out/v20/core"
HD = ROOT / "hardware"
PROFILE = ROOT / "verification/v10_verify/qualified_octet.json"
PROFILE_HASH = "39a54cdf60e01786acfb05320c5c5966a90d9048f7602e55ca0871e9a0f7c463"
TOP = "hd_depth_path_v20"
SUITE = Path(os.environ.get("OSS_CAD_SUITE", "D:/cerc01/oss-cad-suite"))
MINGW = Path(os.environ.get("MINGW_BIN", "D:/computer/mingw64/bin"))
INC = SUITE / "share/verilator/include"
ENV = dict(os.environ, VERILATOR_ROOT=INC.parent.as_posix(),
           PATH=os.pathsep.join([str(MINGW), str(SUITE / "bin"), os.environ["PATH"]]))
CC = [MINGW / "g++.exe", "-std=c++17", "-Wno-attributes", "-O2",
      "-I.", "-I" + INC.as_posix(), "-I" + (INC / "vltstd").as_posix()]


def require(value, reason):
    if not value:
        raise RuntimeError(reason)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write(path, body):
    with path.open("xb") as f:
        f.write(body if isinstance(body, bytes) else body.encode("utf-8"))


def crlf(raw):
    return raw.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")


def select_sources():
    profile = PROFILE.read_bytes()
    require(sha(crlf(profile)) == PROFILE_HASH or
            sha(profile.replace(b"\r\n", b"\n")) == PROFILE_HASH, "V10 profile changed")
    files = {}
    for name, expected in json.loads(profile)["recipe"]["files"].items():
        key = Path(name).name
        if key in ("championship_v6_wrap.v", "udp_v5_framer.v", "static_pair_accum_v6.v"):
            continue
        body = (HD / name).read_bytes()
        if key == "sgm_feedback_v6.v":
            body = body.replace(b"parameter MIN_CACHE = 0", b"parameter MIN_CACHE = 1")
            body = body.replace(b"sgm_min_cache_v9 aux", b"sgm_min_octet_v9 aux")
            body += b"\n" + (HD / "fpga_core/sgm_min_octet_v9.v").read_bytes() + b"\n"
        if key == "sgm_5path_wta_fused.v":
            body = body.replace(b"parameter LOCAL_CURVE_V9 = 0", b"parameter LOCAL_CURVE_V9 = 1")
            curve = (HD / "fpga_core/sgm_local_curve_v9.v").read_bytes().replace(b"\r\n", b"\n")
            body = crlf(body) + b"\r\n" + curve.rstrip(b"\n") + b"\r\n\r\n"
        if key == "stereo_vision_top.v":
            for before, after in [(b"GRID_VERIFY_V9      = 0", b"GRID_VERIFY_V9      = 1"),
                                  (b"GRID_CRC32_V9= 32'd0", b"GRID_CRC32_V9= 32'h5a0a959d"),
                                  (b"GRID_ID_V9   = 32'd0", b"GRID_ID_V9   = 32'h06000001"),
                                  (b"GRID_EPOCH_V9= 16'd0", b"GRID_EPOCH_V9= 16'd1")]:
                body = body.replace(before, after)
        # The V10 historical curve was concatenated with mixed line endings.
        signed = next((b for b in (body, crlf(body), body.replace(b"\r\n", b"\n"))
                       if sha(b) == expected), None)
        require(signed is not None, f"unexpected RTL {name}")
        files[key] = signed
    require(len(files) == 23, "V10 core roster")
    files[TOP + ".v"] = (HD / ("fpga_sys/" + TOP + ".v")).read_bytes()
    return files


def command(args, cwd, log, env=ENV, timeout=5400):
    print(log.name, flush=True)
    flags = subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS
    with log.open("xb") as f:
        res = subprocess.run(args, cwd=cwd, env=env, stdout=f, stderr=subprocess.STDOUT,
                             creationflags=flags, timeout=timeout)
    if res.returncode:
        print(log.read_text(encoding="utf-8", errors="replace")[-2500:])
    require(not res.returncode, f"failed, see {log}")


def build(d, files=None, top=TOP, parameters=None):
    files = select_sources() if files is None else files
    src, obj = d / "src", d / "obj"
    src.mkdir(parents=True)
    obj.mkdir()
    for name, data in files.items():
        write(src / name, data)
    parameters = dict(parameters or {})
    flags_g = [f"-G{k}={v}" for k, v in sorted(parameters.items())]
    record = dict(synthetic=True, physical=False, calibration=False, top=top,
                  sources={n: sha(data) for n, data in files.items()})
    if parameters:
        record["parameters"] = parameters
    write(d / "sources.json", json.dumps(record, indent=2))
    flags = ["-Wno-" + key for key in "WIDTH CASEINCOMPLETE UNSIGNED CMPCONST UNUSED "
             "UNOPTFLAT DECLFILENAME BLKSEQ LATCH PINMISSING".split()]
    command([SUITE / "bin/verilator_bin.exe", "--cc", "--Mdir", obj.as_posix(),
             "--top-module", top, *flags_g, *flags, *sorted(files)], src, d / "verilate.log")
    sources = [INC / "verilated.cpp", INC / "verilated_threads.cpp", *sorted(obj.glob("*.cpp"))]
    require(len(sources) > 3, "no C++ output")
    write(obj / "compile.rsp", "".join(f'"{p.as_posix()}"\n' for p in sources))
    command([*CC, "-c", "@compile.rsp"], obj, d / "compile.log")
    write(d / "model.json", json.dumps({p.name: sha(p.read_bytes()) for p in obj.glob("*.o")}, indent=2))


def run(d, name, files=None, driver="driver.cpp", extra=()):
    files = select_sources() if files is None else files
    expected = json.loads((d / "sources.json").read_bytes())["sources"]
    require({n: sha(b) for n, b in files.items()} == expected, "RTL changed since build")
    obj, dst = d / "obj", OUT / name
    model = json.loads((d / "model.json").read_bytes())
    for item, h in model.items():
        require(sha((obj / item).read_bytes()) == h, f"object changed {item}")
    dst.mkdir()
    body = (HERE / driver).read_bytes()
    write(dst / "driver.cpp", body)
    write(dst / "link.rsp", "".join(f'"{(obj / item).as_posix()}"\n' for item in model))
    exe = dst / "check.exe"
    command([*CC, "-I" + obj.as_posix(), *extra, "driver.cpp", "@link.rsp", "-lpsapi", "-o", exe],
            dst, dst / "link.log")
    command([exe], dst, dst / "simulation.log")
    print((dst / "simulation.log").read_text(encoding="utf-8"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="model")
    parser.add_argument("--name", default="hd54")
    parser.add_argument("step", choices=("build", "run", "all"), nargs="?", default="all")
    args = parser.parse_args()
    for part in (args.model, args.name):
        require(re.fullmatch(r"[A-Za-z0-9_]{1,32}", part), "run name")
        require((OUT / part).resolve() == OUT / part, "indirect output")
    path = OUT / args.model
    if args.step in ("build", "all"):
        build(path)
    if args.step in ("run", "all"):
        run(path, args.name)
