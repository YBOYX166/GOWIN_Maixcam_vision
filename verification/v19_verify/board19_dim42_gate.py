"""Dim42 offline evidence gate. No programmer, camera, serial or network access."""
import argparse
import json

import board19_gate as base
import board19_dim42_evidence as evidence
import board19_dim42_logic as logic
import board19_dim42_stage as design
import board19_dim42_sta as sta
from board19_pins import check, create, raw, sha


def home(project):
    return design.folder(project, "receipts")


def preflight(project, camera_run=None):
    folder = home(project)
    path = folder/"inputs.json"
    sealing = camera_run is not None
    if not sealing:
        camera_run = json.loads(raw(path))["sccb"]["run"]
    assembly = design.verify(project)
    source = sha(raw(project/"assembly.json"))
    tools = design.tool_check(project)
    pins = evidence.sccb(project, assembly, camera_run)
    bridge = logic.verify(project)
    inherited = evidence.reuse(project, assembly)
    frames = inherited["frames"]
    check(frames["reused_exposures"] == 84 and frames["new_full_exposures"] == 0 and
          assembly["toolchain"] == tools and assembly == design.verify(project)
          and tools == design.tool_check(project) and pins == evidence.sccb(project, assembly, camera_run),
          "evidence changed during verification")
    proof = dict(run=project.name, assembly=source, tools=tools, rollback=design.RECEIPT,
                 firmware=design.FIRMWARE, protocol="OSR2", sccb=pins, integration=bridge,
                 reused=inherited, reused_exposures=84, new_full_exposures=0, physical=False,
                 external_pass=None, low_light_measured=False)
    if sealing:
        check(not any((project/k).exists() for k in
                      ("build.once","status.log","build.log","compiler.err","prj_tasks","contest_board_v9.pds")),
              "input seal must precede placement")
        folder.mkdir()
        create(path, design.dump(proof))
    check(raw(path) == design.dump(proof), "Dim42 input seal changed")
    return sha(raw(path))


def simulate(project, camera_run=None):
    """Short integration only. Never claim a fresh 84-frame replay."""
    if camera_run:
        evidence.sccb(project, design.verify(project), camera_run)
    if design.folder(project, "logic").exists():
        digest = logic.verify(project)
    else:
        digest = logic.run(project)
    if not camera_run:
        return dict(logic=digest, input_seal=None)
    if home(project).exists():
        name = json.loads(raw(home(project)/"inputs.json"))["sccb"]["run"]
        check(name == camera_run, "different camera run already sealed")
        camera_run = None
    return dict(logic=digest, input_seal=preflight(project, camera_run))


def audit(project, seal=False):
    inputs = preflight(project)
    snapshot = design.verify(project)
    timing = sta.implementation(project)
    limits = sta.envelope(project, timing)
    digest = sha(raw(project/base.BIT))
    check(timing["internal_pass"] is True and timing["external_pass"] is None
          and limits["boundary"]["external_pass"] is None and limits["boundary"]["applied"] is False
          and limits["route"]["bit_sha256"] == timing["hashes"][base.BIT.as_posix()] == digest
          and snapshot == design.verify(project) and snapshot["toolchain"] == design.tool_check(project)
          and sha(raw(home(project)/"inputs.json")) == inputs,
          "changed timing, tool, input seal or bitfile")
    summary = dict(run=project.name, firmware=design.FIRMWARE, protocol="OSR2", version=4,
                   bit=base.BIT.as_posix(), sha=digest, internal_pass=True, external_pass=None,
                   resources=timing["resources"], programmed=False, verified_on_board=False,
                   screen_verified=False, measurement_verified=False, low_light_measured=False,
                   reused_exposures=84, new_full_exposures=0)
    record = dict(summary, inputs=inputs, source=sha(raw(project/"assembly.json")), physical=False,
                  tools=snapshot["toolchain"], sta=timing, package=sha(design.dump(limits)),
                  rollback=dict(run=design.BASE, receipt=design.RECEIPT, sha=design.IMAGE))
    for name, data in (("package.json", limits), ("qualification.json", record)):
        path = home(project)/name
        if seal:
            create(path, design.dump(data))
        check(raw(path) == design.dump(data), "changed Dim42 " + name)
    return dict(summary, receipt=sha(design.dump(record)), adapter_checked=False, offline_only=True)


def require_endpoint(project):
    # The endpoint validator checks the pre-existing signed synthetic OSR2 wire.
    # The current wrapper must be byte-identical, including projection and prefix.
    base.require_endpoint(design.PARENT)
    check(raw(project/"src"/design.CORE) == raw(design.PARENT/"src"/design.CORE),
          "changed network wrapper")


def qualify(run):
    """Offline integrity plus caller-supplied adapter identity. Never enumerate or program."""
    project = design.run_path(run)
    require_endpoint(project)
    before = raw(home(project)/"qualification.json")
    result = audit(project)
    check(sha(before) == result["receipt"] and raw(home(project)/"qualification.json") == before,
          "changed Dim42 image receipt")
    require_endpoint(project)
    return dict(result, adapter_checked=True, offline_only=False)


if __name__ == "__main__":
    from track_limits import restrict
    restrict()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    group = parser.add_mutually_exclusive_group(required=True)
    for k in ("simulate", "seal-inputs", "preflight", "seal", "inspect"):
        group.add_argument("--" + k, action="store_true")
    parser.add_argument("--sccb", help="completed standalone dim42_check run name")
    opt = parser.parse_args()
    if (opt.sccb and not (opt.simulate or opt.seal_inputs)) or (opt.seal_inputs and not opt.sccb):
        parser.error("--sccb required for --seal-inputs and optional with --simulate only")
    target = design.run_path(opt.run)
    if opt.simulate:
        result = simulate(target, opt.sccb)
    elif opt.seal_inputs or opt.preflight:
        result = dict(input_seal=preflight(target, opt.sccb), physical=False)
    else:
        result = audit(target, opt.seal)
    print(json.dumps(result, sort_keys=True))
