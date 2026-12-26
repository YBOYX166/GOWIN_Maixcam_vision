"""OSR3 Guard42 build evidence and read-only qualification. Never program hardware."""
import argparse
import json
import re

import board19_gate as base
import board19_osr2_boot_servo as servo
import board19_osr2_epoch as epoch
import board19_osr2_fault_uart as fault
import board19_osr2_guard_gate as guard
import board19_osr3_io as pads
import board19_osr3_packets as packets
import board19_osr3_pins as model
import board19_osr3_sta as sta
import board19_osr3_stage as design
import osr3_tx as tx
from board19_pins import CASES, check, create, raw, sha


def home(project):
    return design.folder(project, "receipts")


def camera(project):
    """Reuse only unchanged Guard42 blocks, with the same exact signed digital evidence."""
    parent = design.PARENT
    item = design.reference()
    check(guard.provenance(parent) == item["guard42"], "rollback boot proof changed")
    immutable = ("contest_board_v9.v", "ov5640_init_rom_v4.v", "ov5640_dual_init_sync.v", "i2c_master.v",
                 "phy_v8.v", "camera_lines_v9.v", "axial_support_v11.v", "contest_stats_v9.v",
                 "latency_uart_v9.v", "uart_tx_8n2.v", "pair_timestamp_v6.v", "vts_servo_fine_v9.v")
    for name in immutable:
        check(raw(project / "src" / name) == raw(parent / "src" / name), "modified Guard42 owner: " + name)
    control = json.loads(design.pinned(design.CONTROL / "control.json", design.BUS))
    check(control["run"] == design.BASE and not control["hardware"] and control["external_pass"] is None
          and len(control["mdio"]) == 4 and len(control["sccb"]) == 64 and control["rejected_mdio_ns"] == 1100
          and control["mdio_limits_ps"] == sta.package.bus.MDIO_PS
          and control["sccb_limits_ps"] == sta.package.bus.SCCB_PS, "management timing proof")
    for name in ("i2c_master.v", "ov5640_dual_init_sync.v", "phy_v8.v"):
        design.pinned(project / "src" / name, control["source"][name])
    result = dict(startup=item["guard42"]["startup"], wake=item["guard42"]["wake"],
                  servo=servo.inspect(parent), fault_uart=fault.inspect(parent),
                  epoch=epoch.inspect(parent, guard.pins.location(parent, "epoch")), control=design.BUS)
    check(result["servo"] == "df1166f300f1b4093b0b272dd7cf19e7eb9fb41323f2b90eff551370fb6eeab7"
          and result["fault_uart"] == "11f97715b4250be4fc2f8342b8652f23dc79d7bd59f4acd08aa59071e34e69aa"
          and result["epoch"] == "b8530d94f573dcec1d440ef3874506fb5574b4ada2ff7615da6ac47726c63e44",
          "changed digital controls")
    return result


def transaction(project, name):
    check(isinstance(name, str) and re.fullmatch(r"osr3_tx_\d{8}_\d{6}_\d{6}", name),
          "expected a full standalone OSR3 transaction run")
    root = design.OUT / name
    before = raw(root / "report.json")
    check(json.loads(before)["full"] is True, "short synthetic runs cannot qualify a build")
    result = tx.inspect(root)
    check(before == raw(root / "report.json") and result["synthetic"] is True and result["physical"] is False
          and result["full"] is True and result["packets"] == result["fcs"] == 1067 and result["commits"] == 1
          and result["xyz_bytes"] == 12792 * 8 and result["raw_bytes"] == 640 * 480 * 7
          and result["mac_faults"] >= 7 and result["queue_negative"] >= 10
          and result["slot_min"] == 2592 and result["gap_min_all"] >= 1490
          and 2 <= result["overlap_slots"] <= result["fifo_peak"] < 26
          and result["emergency_peak"] == 27 and result["drain_grants"] > 0
          and result["nominal_overruns"] == 0 and result["wire_bytes"] == 1478,
          "CRC, overlap, cancellation or drain coverage incomplete")
    for name_rtl in (*design.ADDED, "contest_crc_v9.v", "xyz8_v12.v"):
        design.pinned(project / "src" / name_rtl, result["sources"][name_rtl])
    tools = json.loads(raw(project / "tools.json"))["digests"]
    check(all(result["tools"][k] == tools[k + ".exe"] for k in ("iverilog", "vvp")),
          "MAC tests used a different toolchain")
    return dict(run=name, receipt=sha(before), packets=result["packets"], commits=result["commits"],
                fifo_peak=result["fifo_peak"], overlap=result["overlap_slots"],
                emergency=result["emergency_peak"], xyz=result["xyz"], certificate=result["certificate"])


def preflight(project, tx_run=None):
    """Always reconstruct each witness. Only a named transaction can create a new input seal."""
    root = home(project)
    target = root / "inputs.json"
    sealing = tx_run is not None
    if not sealing:
        tx_run = json.loads(raw(target))["transaction"]["run"]
    assembly = design.verify(project)
    tools = design.tool_check(project)
    origin = sha(raw(project / "assembly.json"))
    independent = transaction(project, tx_run)
    startup = camera(project)
    panel = pads.verify(project)
    frames, wire = packets.verify(project)
    check(assembly["receiver_mode"] == "OSR3" and assembly["guard42"] and assembly["version"] == 5
          and frames["complete"] == 34 and frames["rejected"] == 6 and frames["continuous"] == 50
          and frames["first_second"] == 42 and frames["displays"] == 50
          and frames["all_pixels"] == 25804800 and frames["all_xyz_slots"] == 1074528
          and frames["assembly"] == origin and frames["tools"] == tools
          and design.verify(project) == assembly and design.tool_check(project) == tools,
          "insufficient coverage or source drift")
    proof = dict(run=project.name, assembly=origin, tools=tools, rollback=design.RECEIPT,
                 transaction=independent, camera=startup, pads=panel, packets=wire,
                 synthetic_exposures=84, rejected=6, scans=126, physical=False, external_pass=None)
    if sealing:
        check(not any((project / key).exists() for key in ("build.once", "status.log", "build.log", "prj_tasks")),
              "input seal must precede implementation")
        root.mkdir()
        create(target, design.dump(proof))
    check(raw(target) == design.dump(proof), "changed preflight")
    return sha(raw(target))


def simulate(project, tx_run, jobs):
    """Each stage writes once. Completed stages are independently rechecked on resume."""
    design.verify(project)
    design.tool_check(project)
    if tx_run:
        transaction(project, tx_run)
    if design.folder(project, "io").exists():
        pads.verify(project)
    else:
        pads.run(project)
    wd = model.home(project)
    if wd.exists():
        model.audited(project)
    else:
        model.compile_model(project)
    missing = [i for i in CASES if not (wd / str(i)).exists()]
    if not (wd / "packets.json").exists():
        model.simulate(project, missing, not design.folder(project, "stream").exists(), jobs)
        packets.verify(project, seal=True)
    else:
        packets.verify(project)
    if tx_run:
        return preflight(project, None if home(project).exists() else tx_run)
    return sha(raw(wd / "packets.json"))


def audit(project, seal=False):
    proof = preflight(project)
    snapshot = design.verify(project)
    timing = sta.implementation(project)
    external = sta.envelope(project, timing)
    bit = project / base.BIT
    digest = sha(raw(bit))
    check(timing["internal_pass"] is True and timing["external_pass"] is None
          and external["boundary"]["external_pass"] is None and external["boundary"]["applied"] is False
          and digest == timing["hashes"][base.BIT.as_posix()]
          and snapshot == design.verify(project) and sha(raw(home(project) / "inputs.json")) == proof
          and design.tool_check(project) == json.loads(raw(home(project) / "inputs.json"))["tools"],
          "source, implementation or evidence changed during audit")
    record = dict(run=project.name, firmware="OSR3_GUARD42", protocol="OSR3", version=5, inputs=proof,
                  source=sha(raw(project / "assembly.json")), tools=sha(raw(project / "tools.json")),
                  bit=bit.as_posix(), sha=digest, sta=timing, package=sha(design.dump(external)),
                  rollback=dict(run=design.BASE, receipt=design.RECEIPT, sha=design.IMAGE),
                  programmed=False, physical=False, screen_verified=False, measurement_verified=False,
                  external_pass=None)
    results = {"package.json": design.dump(external), "qualification.json": design.dump(record)}
    for name, body in results.items():
        target = home(project) / name
        if seal:
            create(target, body)
        check(raw(target) == body, "changed OSR3 " + name)
    return dict(run=project.name, firmware="OSR3_GUARD42", protocol="OSR3",
                bit=bit.as_posix(), sha=digest, receipt=sha(results["qualification.json"]),
                internal_pass=True, external_pass=None, adapter_checked=False, offline_only=True,
                programmed=False, verified_on_board=False, resources=timing["resources"])


def require_endpoint(project):
    # Compare with a freshly supplied local adapter using the original
    # endpoint validator. The actual OSR3 frames must carry that same endpoint.
    base.require_endpoint(design.PARENT)
    prefix, _ = design.binding(raw(design.PARENT / "src" / design.CORE))
    check(raw(model.home(project) / "0/packets.bin")[:50] == prefix, "OSR3 endpoint changed")


def qualify(run):
    """Offline integrity plus caller-supplied adapter match. No programming or discovery."""
    project = design.run_path(run)
    require_endpoint(project)
    result = audit(project)
    require_endpoint(project)
    return dict(result, adapter_checked=True, offline_only=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    action = parser.add_mutually_exclusive_group(required=True)
    for key in ("simulate", "seal-inputs", "preflight", "seal", "inspect"):
        action.add_argument("--" + key, action="store_true")
    parser.add_argument("--tx", help="full osr3_tx_* run name")
    parser.add_argument("--jobs", type=int, choices=(1, 2), default=1)
    arg = parser.parse_args()
    if bool(arg.tx) and not (arg.simulate or arg.seal_inputs) or (arg.seal_inputs and not arg.tx):
        parser.error("--tx belongs to --simulate or --seal-inputs and is required for --seal-inputs")
    project = design.run_path(arg.run)
    if arg.simulate:
        result = dict(simulation=simulate(project, arg.tx, arg.jobs), input_seal=bool(arg.tx))
    elif arg.preflight or arg.seal_inputs:
        result = dict(input_seal=preflight(project, arg.tx), physical=False)
    else:
        result = audit(project, seal=arg.seal)
    print(json.dumps(result, sort_keys=True))
