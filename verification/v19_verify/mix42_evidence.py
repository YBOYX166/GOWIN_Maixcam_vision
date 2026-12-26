"""Read-only witnesses for a Bank42/E99 transport with the DIM42 light controller.

Do not run an older simulation in a parent directory.  Its transport fixture
has no live gain loop. Its 84 full frames can be reused ONLY at its exact
operating point, and only after a fresh positive and negative Yosys proof.
"""
import json

import board19_dim42_evidence as camera
import board19_mix42_stage as mix
import board19_osr3_gate as bank
import board19_osr3_io as pads
import board19_osr3_packets as packets
import board19_osr3_pins as model
import dim42_check as sccb
from board19_pins import check, pins, raw, sha


def inputs(owner, path, receipt):
    root = owner.folder(path, "receipts")
    prior = json.loads(mix.pinned(root/"qualification.json", receipt))
    return json.loads(mix.pinned(root/"inputs.json", prior["inputs"]))


def endpoints(project, manifest):
    """Recheck both parents and construct a path-normalized comparison map."""
    official = mix._normalize(project, manifest)
    common, transport, dark = mix.parents()
    check(set(official) == set(transport)
          and {k for k in transport if transport[k] != official[k]} == {mix.ENGINE, mix.INIT}
          and mix.mix.digest(official) == mix.TRIAL_SOURCE, "unsigned transport changes")
    prefix, meter = mix.mix._meter(official[mix.ENGINE])
    check(prefix == mix.mix._meter(transport[mix.ENGINE])[0]
          and meter == mix.mix._meter(dark[mix.ENGINE])[1]
          and meter != mix.mix._meter(transport[mix.ENGINE])[1]
          and all(official[k] == dark[k] for k in
                  (*sccb.HDL, "contest_board_v9.v", mix.INIT)),
          "changed sensor pin path, module boundary or controller")
    return official, common, dark


def management(official, common, dark):
    old = inputs(mix.dim, mix.DIM42, mix.DIM42_RECEIPT)
    manifest = json.loads(mix.pinned(mix.DIM42/"assembly.json", mix.DIM42_ASSEMBLY))
    pins_proof = camera.sccb(mix.DIM42, manifest, old["sccb"]["run"])
    check(pins_proof == old["sccb"] and len(pins_proof["scenarios"]) == 11,
          "missing independent DIM42 pin evidence")
    # The old bench compiles the DIM42 controller, its meter suffix and
    # seven bus owners, with two text fragments of the same board module.
    # Never claim its OSR2 wrapper was a fresh OSR3 bench.
    legacy, current = sccb.fixture(common, dark), sccb.fixture(common, official)
    names = set(legacy)-{mix.ENGINE}
    check(names == set(current)-{mix.ENGINE} and mix.INIT in names
          and all(legacy[k] == current[k] for k in names)
          and mix.mix._meter(legacy[mix.ENGINE])[1] == mix.mix._meter(current[mix.ENGINE])[1],
          "changed SCCB fixture")
    startup = camera.inherited_startup(official, mix.reference())
    return dict(source=mix.DIM42_RUN, sccb=pins_proof, startup_only=startup,
                meter=sha(mix.mix._meter(official[mix.ENGINE])[1]), new_pin_scenarios=0)


def panel(official, old):
    """Check original tests and outputs in place, not the old elaborator's scratch files."""
    tests, rtl, _, meta = pads.inputs(mix.OSR3)
    root = mix.tx.folder(mix.OSR3, "io")
    before = mix.pinned(root/"receipt.json", old["pads"])
    item = json.loads(before)
    check(all(item[k] == v for k, v in meta.items())
          and set(item["checks"]) == set(tests) == set(pads.base.JOBS)
          and all(official[p.name] == raw(p) for p in rtl)
          and official["contest_board_v9.v"] == raw(mix.OSR3/"src"/"contest_board_v9.v"),
          "different I/O inputs or scope")
    for job in pads.base.JOBS:
        log = raw(root/(job+".log"))
        text = log.decode("utf8").replace("\r\n", "\n")
        check(item["checks"][job] == dict(log=sha(log), result=pads.base.validate(job, text)),
              "bad I/O evidence")
        if job == "hdmi_guard_wire_test":
            check("PASS OSR3" in text and "14 segments" in text, "missing malformed tail controls")
    check(before == raw(root/"receipt.json"), "I/O evidence drift")
    return dict(receipt=old["pads"], jobs=sorted(tests), new_pin_tests=0)


def full_frames(logic, old):
    fixed, growth = (logic["formal"][k] for k in ("fixed", "old_ceiling"))
    check(logic["aperture"] == [4096, 32] and logic["new_full_exposures"] == 0
          and fixed["negative"] is False and (fixed["proven"], fixed["unproven"]) == (558, 0)
          and growth["negative"] is True and (growth["proven"], growth["unproven"]) == (557, 1),
          "meter not proven at fixture or failed to change at 15680/248")
    sources, spec, _ = model.fixture(mix.OSR3)
    shell = sources[pins.HARN]
    check(all(shell.count(token) == 1 for token in (
          b"wire [19:0] exp_q4=4096;", b"wire [9:0] gain_q4=32;", b"contest_path_v9 engine(",
          b"exp_q4,gain_q4,stream_ok && vts_ready && !vts_req,pause,adjust,new_e,new_g,meter_info,region);"))
          and b"u_init" not in shell and b"ov5640_dual_init_sync" not in shell
          and sha(mix.mix._meter(sources[mix.ENGINE])[0]) == logic["transport"]
          and sha(mix.mix._meter(sources[mix.ENGINE])[1]) == logic["meter_before"],
          "fixed fixture changed or sensor path now active")
    # This re-decodes all old MAC bytes, not only a count in a summary.
    frames, receipt = packets.verify(mix.OSR3)
    check(receipt == old["packets"] and frames["assembly"] == spec["assembly"] == mix.OSR3_ASSEMBLY
          and frames["tools"] == spec["tools"] == old["tools"]
          and frames["physical"] is False and frames["synthetic"] is True
          and frames["complete"] == 34 and frames["rejected"] == 6 and frames["continuous"] == 50
          and frames["first_second"] == 42 and frames["displays"] == 50
          and frames["all_pixels"] == 25804800 and frames["all_xyz_slots"] == 1074528
          and old["scans"] == 126, "wrong OSR3 evidence")
    return dict(source=mix.OSR3_RUN, receipt=receipt, fixture=sha(shell), exposure_q4=4096,
                gain_q4=32, reused_exposures=84, new_full_exposures=0, rejected=6, scans=126,
                pixels=frames["all_pixels"], xyz=frames["all_xyz_slots"])


def verify(project, manifest, logic):
    official, common, dark = endpoints(project, manifest)
    old = inputs(mix.tx, mix.OSR3, mix.OSR3_RECEIPT)
    tx = bank.transaction(project, old["transaction"]["run"])
    check(tx == old["transaction"] and logic["source"] == sha(raw(project/"assembly.json"))
          and logic["tools"] == manifest["toolchain"] and logic["run"] == project.name
          and sha(mix.mix._meter(official[mix.ENGINE])[1]) == logic["meter_after"],
          "transaction or experiment mismatch")
    return dict(camera=management(official, common, dark), transaction=tx, io=panel(official, old),
                frames=full_frames(logic, old), source=mix.OSR3_RECEIPT, camera_source=mix.DIM42_RECEIPT,
                physical=False, external_pass=None)
