"""Verify the signed evidence used by Dim42 and the scope of its reuse."""
import json
import mmap
import re

import board19_gate as base
import board19_io as io
import board19_management as bus
import board19_osr2_boot_servo as servo
import board19_osr2_epoch as epoch
import board19_osr2_fault_uart as fault
import board19_osr2_guard_gate as guard
import board19_osr3_pins as dvp
import board19_dim42_stage as design
from board19_pins import check, raw, sha, pins, change


def file_matches(path, expected):
    check(path.resolve(strict=True) == path and path.is_file(), "redirected evidence")
    with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        check(sha(data) == expected, "changed artifact " + path.name)


def normalized(project, manifest):
    """Undo only the two absolute memory initialization paths for the standalone bench."""
    files = {k:design.pinned(project/"src"/k,h) for k,h in manifest["hdl"].items()}
    files[design.PROFILE] = change(files[design.PROFILE], (project/"src").as_posix().encode("ascii"),
                                   (design.PARENT/"src").as_posix().encode("ascii"), 2)
    return files


def sccb(project, manifest, name):
    import dim42_check as pin
    check(isinstance(name, str) and re.fullmatch(r"dim42_[0-9]{8}_[0-9]{6}_[0-9]{6}", name),
          "pass the standalone dim42_check run name without a placement seed")
    root = design.OUT/name
    report = raw(root/"report.json")
    files = normalized(project, manifest)
    data = pin.inspect(root, files)
    cases = ("legacy", "candidate", "rb_left", "rb_right", "transient", "shutter",
             "mode", "flip", "nak", "timeout", "vts")
    tools = json.loads(raw(project/"tools.json"))["digests"]
    check(raw(root/"report.json") == report and data["version"] == design.VERSION and data["passed"] is True
          and data["synthetic"] is True and data["hardware"] is False and data["accelerated"] is True
          and data["baseline"] == design.BASE and data["candidate_digest"] == design.TRIAL_SOURCE
          and data["sources"] == {k:sha(v) for k,v in files.items()} and tuple(data["tests"]) == cases
          and data["tools"] == {k:tools[k+".exe"] for k in ("iverilog", "vvp")},
          "wrong SCCB artifact, tool or incomplete scenario coverage")
    tests = data["tests"]
    check(all(rows[0] == "START legacy=0 nominal=784,784 readback=14,14 release=2"
              for rows in tests.values()) and tests["legacy"][-1] == "LEGACY ceiling=248 resume=248"
          and tests["candidate"][-1] == "CANDIDATE ceiling=372 restore=248 no_intermediate=1"
          and [int(g) for g in re.findall(r"gain=(\d+) exposure=15680", "\n".join(tests["candidate"]))] ==
              [372, 248, 186, 248, 372] and
          all(tests[k][-1].endswith("effects=0") for k in ("rb_left","rb_right","shutter","mode","flip","nak","timeout"))
          and "TRANSIENT" in tests["transient"][-1] and "VTS" in tests["vts"][-1],
          "incomplete SCCB nominal, refusal, retry or arbitration tests")
    return dict(run=name, receipt=sha(report), inputs=data["inputs"], derived=data["derived"],
                version=data["version"], scenarios=list(cases), accelerated=True, hardware=False)


def inherited_startup(files, item):
    parent = design.PARENT
    check(guard.provenance(parent) == item["guard42"], "wrong rollback boot proof")
    old = raw(parent/"src"/design.INIT)
    check(files[design.INIT].split(b"                S_DONE: begin")[0] ==
          old.split(b"                S_DONE: begin")[0], "pre-S_DONE guard changed")
    control = json.loads(design.pinned(design.CONTROL/"control.json", design.BUS))
    check(control["run"] == design.BASE and control["hardware"] is False and control["external_pass"] is None
          and len(control["mdio"]) == 4 and len(control["sccb"]) == 64 and control["rejected_mdio_ns"] == 1100
          and control["mdio_limits_ps"] == bus.MDIO_PS and control["sccb_limits_ps"] == bus.SCCB_PS,
          "wrong management fixture")
    # The pin timing sweep instantiates only these exact unmodified bus owners.
    for name in ("i2c_master.v", "phy_v8.v"):
        check(sha(files[name]) == control["source"][name], "bus owner changed")
    check(sha(old) == control["source"][design.INIT] and
          b"2'd2, cur_bus, 1'b0, xfer_rd, 1'b1" in files[design.INIT] and
          b"CLK_FREQ    = 27000000" in files["contest_board_v9.v"], "SCCB timing parameters changed")
    result = dict(source=design.BASE, boot_only=item["guard42"]["startup"], wake=item["guard42"]["wake"],
                  servo=servo.inspect(parent), fault_uart=fault.inspect(parent),
                  epoch=epoch.inspect(parent, guard.pins.location(parent, "epoch")), pin_timing=design.BUS)
    check(result["servo"] == "df1166f300f1b4093b0b272dd7cf19e7eb9fb41323f2b90eff551370fb6eeab7"
          and result["fault_uart"] == "11f97715b4250be4fc2f8342b8652f23dc79d7bd59f4acd08aa59071e34e69aa"
          and result["epoch"] == "b8530d94f573dcec1d440ef3874506fb5574b4ada2ff7615da6ac47726c63e44",
          "changed digital controls")
    return result


def transport(files, item):
    mac = item["mac"]
    check(mac == json.loads(raw(design.PARENT/"packet/receipt.json")) and mac["packets"] == 1280
          and mac["xyz"] == 12792 and not mac["physical"] and mac["source"] == design.ASSEMBLY,
          "wrong all-ordinal MAC proof")
    file_matches(design.PARENT/"packet/wire.bin", mac["wire"])
    root = guard.pins.location(design.PARENT, "io")
    record = json.loads(design.pinned(root/"receipt.json", item["io"]))
    check(record["run"] == design.BASE and not record["physical"] and set(record["checks"]) == set(io.JOBS)
          and all(sha(files[k]) == v for k,v in record["sources"].items())
          and record["inputs"]["contest_board_v9.v"] == sha(files["contest_board_v9.v"])
          and record["inputs"][io.link.MODEL.name] == sha(raw(io.link.MODEL)), "changed DDR or MAC inputs")
    for name, proof in record["checks"].items():
        log = design.pinned(root/(name+".log"), proof["sha"])
        check(io.validate(name, log.decode("utf-8")) == proof["result"], "changed pad or HDMI evidence")
    return dict(mac=mac["wire"], io=item["io"], checks=sorted(record["checks"]))


def full_frames(files, item):
    small, trial, stream, fixture = dvp.prior()
    root = design.PINS
    previous = json.loads(raw(design.PARENT/"assembly.json"))["hdl"]
    check(stream["fixture"] == item["trace"] and small["packets"] == item["packets"] == 46427
          and small["modeled_sccb"] is True and small["camera_pixels"] == 34*640*480 and
          all(row["slots"][0] == 2160 and row["emergency"] == 0 and row["peak"] < 26 and
              row["peak_100us"] == 6 and row["peak_1ms"] == 58 for row in small["tests"])
          and stream["displayed"] == 50 and stream["first_second"] == 42 and stream["scans"] == 71
          and stream["tx_packets"] == 64000 and stream["slots"][0:4:2] == [2160, 0]
          and stream["peak_100us"] == 6 and stream["peak_1ms"] == 58 and stream["fifo"] == 24
          and 41.99 < stream["tx_fps"] < 42.06, "DVP, integrity, pacing or HDMI baseline")
    harness = {pins.HARN, "classic.cpp", "servo.cpp"}
    check(set(trial["inputs"]) == (set(previous)-{"build.tcl", "io_v8.fdc", "contest_board_v9.v"}) | harness
          and {k for k,v in files.items() if sha(v)!=previous[k]} == set(design.EDITED),
          "non-meter change to the original DVP design")
    for name, h in trial["inputs"].items():
        design.pinned(root/"src"/name, h)
        if name not in harness:
            check(h == previous[name], "signed simulator did not use the rollback sources")
    shell = raw(root/"src"/pins.HARN)
    check(b"ov5640_dual_init_sync" not in shell and b"wire [19:0] exp_q4=4096;" in shell and
          b"wire [9:0] gain_q4=32;" in shell and b"contest_path_v9 engine(" in shell,
          "equivalence condition not satisfied")
    for name,digest in {**small["model"], **fixture["inputs"]}.items():
        folder = root if name in ("signed.json","trial.json","packets.json") else root/"obj"
        file_matches(folder/name, digest)
    file_matches(design.STREAM/"stream.cpp", fixture["driver"])
    file_matches(design.STREAM/"stream.exe", fixture["binary"])
    for row in small["tests"]:
        for key, fn in (("trace","trace.txt"), ("frames","packets.bin")):
            file_matches(root/str(row["index"])/fn, row[key])
    for key, fn in (("trace","trace.txt"),("wire","packets.bin")):
        file_matches(design.STREAM/fn, stream[key])
    return dict(source=design.BASE, short=item["trace"], continuous=design.STEADY,
                accepted=34, rejected=6, long=50, scans=126, packets=110427, first_second=42,
                fixture_exposure_q4=4096, fixture_gain_q4=32, new_full_exposures=0, reused_exposures=84)


def reuse(project, manifest):
    item = design.reference()
    files = normalized(project, manifest)
    base.parent()
    return dict(startup=inherited_startup(files,item), transport=transport(files,item),
                frames=full_frames(files,item))
