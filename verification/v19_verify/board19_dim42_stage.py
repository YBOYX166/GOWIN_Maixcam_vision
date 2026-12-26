"""Create or check one isolated Dim42 source tree. No discovery, PDS or programmer."""
import argparse
from datetime import datetime
import os
from pathlib import Path
import re

import board19_osr3_stage as original
from board19_pins import check, create, raw, sha, change
from board19_osr3_stage import (PARENT, PINS, STREAM, CONTROL, BIT, RECEIPT, IMAGE, ASSEMBLY,
                               STEADY, BUS, OSS, OUT, CORE, panel, guard, constraints, reference, dump, pinned)

HERE = Path(__file__).resolve().parent
BASE = PARENT.name
ROUTE = HERE / "route_dim42.ps1"
ENGINE, INIT, PROFILE = "contest_path_v9.v", "ov5640_dual_init_sync.v", "depth_profile.vh"
METER = b"module exposure_meter_v10 #("
VERSION = "dim42-v1"
FIRMWARE = "OSR2_DIM42"
WIRE = dict(receiver_mode="OSR2", version=4, samples=240, packet_count=1280,
            slot_ticks=2160, high_water=26, stride=5, calibration_epoch=99, raw_pixel_crc_stride=7)
# These two digests independently bind the reviewed candidate, before path relocation.
EDITED = {ENGINE: "3947f3f110e74b4ec439f88bcc5cde31ea0cd2e9489c8bef3c232f3f69680df9",
          INIT: "caec769520f237adf0e5c40e09a6e8bd6209f7c1506b4b84f0befb948bd13ca0"}
TRIAL_SOURCE = "242e0fc063f8b929315366457cdc7afb61494673712675e5859744b9cf0cede0"


def run_path(name):
    check(isinstance(name, str) and re.fullmatch(r"dim42_[0-9]{8}_[0-9]{6}_[0-9]{6}_s1", name),
          "expected dim42_YYYYMMDD_hhmmss_ffffff_s1")
    project = OUT / name
    check(project.resolve() == project, "redirected Dim42 project")
    return project


def folder(project, kind):
    check(project == run_path(project.name) and kind in ("logic", "receipts"), "wrong Dim42 evidence root")
    path = OUT / ("board19_dim42_" + kind + "_" + project.name[6:])
    check(path.resolve() == path, "redirected Dim42 evidence")
    return path


def scripts():
    roles = ("board19_profile", "board19_gate", "board19_external", "board19_management",
             "board19_io", "board19_pins", "board19_packets", "board19_osr2_audit",
             "board19_osr2_guard_boundary", "board19_osr2_guard_support", "board19_osr2_guard_gate",
             "board19_osr2_guard_pins", "board19_osr2_boot_servo", "board19_osr2_epoch",
             "board19_osr2_fault_uart", "board19_osr2_startup", "board19_osr2_wake",
             "board19_osr3_stage", "board19_osr3_pins", "board19_osr3_sta",
             "stage_osr", "stage_osr2", "stage_osr2_guard", "track_limits", "test_mac",
             "dim42_source")
    paths = [HERE / (k+".py") for k in roles] + sorted(HERE.glob("board19_dim42*.py"))
    # The separate SCCB checker, pin peer, generated benches and event traces
    # are bound by their own verified report in inputs.json before implementation.
    paths.extend([ROUTE, HERE / "board19_sgm_post.sv"])
    check(len(set(paths)) == len(paths), "ambiguous Dim42 verifier")
    return {p.name: sha(raw(p)) for p in paths}


def tools():
    data = original.tools()
    data["digests"]["yosys.exe"] = sha(raw(OSS / "bin/yosys.exe"))
    return data


def tool_check(project):
    data = raw(project / "tools.json")
    check(data == dump(tools()), "different Dim42 toolchain")
    return sha(data)


def baseline():
    reference()
    prior = guard.verify(PARENT)
    original_files = {k: pinned(PARENT/"src"/k, h) for k, h in prior["hdl"].items()}
    check(prior["guard42"] is True and all(prior[k] == v for k, v in WIRE.items())
          and set(p.name for p in (PARENT/"src").iterdir()) == set(original_files),
          "wrong OSR2 Guard42 baseline")
    return original_files


def validate_edits(before, after):
    check(set(before) == set(after) and
          {name: sha(data) for name, data in after.items() if data != before[name]} == EDITED,
          "unexpected change outside the reviewed Dim42 patch")
    left, meter = after[ENGINE].split(METER)
    check(left == before[ENGINE].split(METER)[0] and meter.count(b"endmodule") == 1
          and b"localparam [19:0] LIMIT=20'd15680;" in meter and b"MAX_GAIN=10'd248;" in meter,
          "depth, packet or base exposure logic changed")
    start = b"                S_DONE: begin"
    end = b"                        {ae_e0,ae_e1,ae_e2}<={4'b0,ev_e};"
    check(before[INIT].split(start)[0] == after[INIT].split(start)[0]
          and before[INIT].split(end)[-1] == after[INIT].split(end)[-1]
          and all(data.count(start) == data.count(end) == 1 for data in (before[INIT], after[INIT]))
          and b"if(locked_g>10'd248){ae_g0,ae_g1}<=16'd248;" in after[INIT],
          "camera initialization, startup clamp, write or verification path changed")


def source(project, tool_digest):
    import dim42_source as camera
    check(project == run_path(project.name), "invalid Dim42 root")
    before = baseline()
    files = camera.transform(dict(before))
    check(camera.VERSION == VERSION and camera.digest(files) == TRIAL_SOURCE, "unreviewed Dim42 revision")
    validate_edits(before, files)
    old = (PARENT / "src").as_posix().encode("ascii")
    new = (project / "src").as_posix().encode("ascii")
    files[PROFILE] = change(files[PROFILE], old, new, 2)
    check(change(files[PROFILE], new, old, 2) == before[PROFILE] and
          {k for k in files if files[k] != before[k]} == {ENGINE, INIT, PROFILE} and
          sum(k.endswith(".v") for k in files) == 62 and files["io_v8.fdc"] == raw(panel.PARENT/"src/io_v8.fdc"),
          "wrong profile, constraints or HDL set")
    record = dict(run=project.name, seed=1, parent=BASE, parent_receipt=RECEIPT, parent_source=ASSEMBLY,
                  rollback_sha=IMAGE, firmware=FIRMWARE, experiment=VERSION, trial_source=TRIAL_SOURCE,
                  guard42=True, gain_q4=[248, 372],
                  max_exposure_q4=15680, xyz_slots=12792, toolchain=tool_digest, constraints=panel.PROFILE,
                  hdl={k:sha(v) for k,v in files.items()}, sources=scripts(), experimental=True,
                  programmed=False, external_pass=None, **WIRE)
    return files, record


def verify(project):
    files, meta = source(project, sha(raw(project/"tools.json")))
    check(raw(project/"assembly.json") == dump(meta), "changed Dim42 assembly")
    for directory, items in ((project/"src", files), (project/panel.NAME, constraints())):
        check(directory.resolve(strict=True) == directory and {p.name:raw(p) for p in directory.iterdir()} == items,
              "changed, extra or redirected design input")
    return meta


def stage(seed=1):
    check(seed == 1, "Dim42 fixes placement seed 1")
    project = run_path(f"dim42_{datetime.now():%Y%m%d_%H%M%S_%f}_s1")
    tools_data = dump(tools())
    files, meta = source(project, sha(tools_data))
    profile = constraints()
    check(not any(folder(project, kind).exists() for kind in ("logic", "receipts")), "occupied evidence path")
    project.mkdir()
    for directory, items in ((project/"src", files), (project/panel.NAME, profile)):
        directory.mkdir()
        for name, data in items.items():
            create(directory/name, data)
    create(project/"tools.json", tools_data)
    create(project/"assembly.json", dump(meta))
    check(verify(project) == meta and tool_check(project) == meta["toolchain"], "unstable Dim42 stage")
    return project.name


def environment(work):
    return dict(os.environ, TEMP=str(work), TMP=str(work), TMPDIR=str(work),
                PATH=os.pathsep.join([str(OSS/"bin"), str(OSS/"lib"), os.environ["PATH"]]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    action = ap.add_mutually_exclusive_group(required=True)
    action.add_argument("--stage", type=int, choices=[1])
    action.add_argument("--verify")
    opt = ap.parse_args()
    if opt.stage:
        print(stage(opt.stage))
    else:
        d = run_path(opt.verify)
        check(verify(d)["toolchain"] == tool_check(d), "toolchain drift")
        print(d.name)
