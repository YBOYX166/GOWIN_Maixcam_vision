"""Preflight and sign-off for a separate MIX42 SRAM candidate. Never programs a board."""
import argparse
import json
from pathlib import Path

import board19_gate as base
import board19_mix42_stage as design
import board19_osr3_gate as bank
from board19_pins import check, create, raw, sha
import mix42_evidence as evidence
import mix42_logic as logic
import mix42_sta as sta
import mix42_transit as transit

VALID = dict(cases=4, packets=10, tails=4, commits=4, cancels=2, blocked=32, rises=1,
             falls=1, readback_faults=3, vts_preemptions=1, recovered=2)
SCOPE = dict(protocol="OSR3", firmware="OSR3_DIM42", version=5, external_pass=None,
             reused_exposures=84, new_full_exposures=0, programmed=False, physical=False,
             measurement_verified=False, screen_verified=False, low_light_measured=False)


def home(project):
    return design.folder(project, "receipts")


def scripts():
    files = [Path(m.__file__).resolve() for m in (evidence, logic, sta, transit)]
    files += [Path(__file__).resolve(), design.HERE/"mix42_transit_tb.v"]
    check(len(set(files)) == len(files) and all(p.parent == design.HERE for p in files), "mixed gate paths")
    return {p.name: sha(raw(p)) for p in files}


def crossing(project, source, tools, short, seam):
    for test in short, seam:
        check(test["run"] == project.name and test["source"] == source and test["tools"] == tools
              and test["firmware"] == SCOPE["firmware"] and test["protocol"] == SCOPE["protocol"]
              and test["physical"] is False and test["synthetic"] is True and test["hardware"] is False
              and test["low_light_measured"] is False and test["new_full_exposures"] == 0,
              "wrong integration provenance")
    top = short["top"]
    check(short["elaboration"]["rtl"] == 61 and short["elaboration"]["stubs"] == base.STUBS
          and top["states"] == 84 and top["clock_edges"] == 196 and top["exposure_handovers"] == 6
          and top["vts_preemptions"] == 1, "incomplete whole-top controller test")
    elab = seam["elaboration"]
    check(seam["version"] == 5 and seam["external_pass"] is None and seam["summary"] == VALID
          and len(seam["cases"]) == 4 and elab["staged"] == 61 and elab["rtl"] == 60
          and elab["interface"] == "stereo_vision_top.v" and elab["top"] == "mix42_transit",
          "missing queue tail, VTS, interlock or readback recovery")
    return dict(logic=short["receipt"], transit=seam["receipt"], transfer=seam["summary"],
                full_elaboration=61, vision_black_box_in_transit=True, control=top)


def preflight(project, *, seal=False):
    target = home(project)/"inputs.json"
    check(not seal or (not target.parent.exists() and not any((project/name).exists() for name in
          ("build.once", "status.log", "build.log", "compiler.err", "prj_tasks"))),
          "input seal follows staging and precedes implementation")
    codes = scripts()
    manifest = design.verify(project)
    tools = design.tool_check(project)
    source = sha(raw(project/"assembly.json"))
    check(all(manifest[k] == value for k, value in design.WIRE.items())
          and manifest["firmware"] == SCOPE["firmware"] and manifest["seed"] == 1
          and manifest["guard42"] and manifest["bank42"] and manifest["dim42"],
          "unexpected MIX42 wire or camera policy")
    short, seam = logic.verify(project), transit.verify(project)
    combined = crossing(project, source, tools, short, seam)
    earlier = evidence.verify(project, manifest, short)
    check(earlier["frames"]["reused_exposures"] == 84 and earlier["frames"]["new_full_exposures"] == 0
          and design.verify(project) == manifest and tools == design.tool_check(project)
          and short == logic.verify(project) and seam == transit.verify(project)
          and codes == scripts(), "changing preflight input")
    body = design.dump(dict(run=project.name, assembly=source, tools=tools, gates=codes,
                            reused=earlier, integration=combined, **SCOPE))
    if seal:
        target.parent.mkdir()
        create(target, body)
    check(raw(target) == body, "MIX42 input seal drift")
    return sha(body)


def audit(project, *, seal=False):
    signature = preflight(project)
    root = home(project)
    manifest = design.verify(project)
    timing, package = sta.implementation(project, root/"inputs.json")
    image = project/base.BIT
    digest = sha(raw(image))
    check(timing["hashes"][base.BIT.as_posix()] == digest and design.verify(project) == manifest
          and design.tool_check(project) == manifest["toolchain"]
          and signature == sha(raw(root/"inputs.json")) and scripts() == json.loads(raw(root/"inputs.json"))["gates"],
          "source, verification inputs or program changed")
    boundary = design.dump(package)
    record = dict(run=project.name, inputs=signature, source=sha(raw(project/"assembly.json")),
                  tools=manifest["toolchain"], bit=base.BIT.as_posix(), sha=digest, sta=timing,
                  package=sha(boundary), rollback=dict(run=design.OSR3_RUN, receipt=design.OSR3_RECEIPT,
                  sha=design.OSR3_IMAGE), **SCOPE)
    files = {"package.json": boundary, "qualification.json": design.dump(record)}
    if seal:
        check(not any((root/file).exists() for file in files), "qualification already started")
    for file, data in files.items():
        if seal:
            create(root/file, data)
        check(raw(root/file) == data, "changed MIX42 " + file)
    return dict(run=project.name, bit=base.BIT.as_posix(), sha=digest, receipt=sha(files["qualification.json"]),
                internal_pass=True, adapter_checked=False, offline_only=True, verified_on_board=False,
                resources=timing["resources"], **SCOPE)


def qualify(run):
    """The current bound NIC must match the exact inherited MAC and packet prefix."""
    project = design.run_path(run)
    bank.require_endpoint(design.OSR3)
    report = audit(project)
    bank.require_endpoint(design.OSR3)
    return dict(report, adapter_checked=True, offline_only=False)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run")
    action = cli.add_mutually_exclusive_group(required=True)
    for key in ("seal-inputs", "preflight", "seal", "inspect"):
        action.add_argument("--"+key, action="store_true")
    args = cli.parse_args()
    root = design.run_path(args.run)
    if args.seal_inputs or args.preflight:
        out = dict(input_seal=preflight(root, seal=args.seal_inputs), physical=False)
    else:
        out = audit(root, seal=args.seal)
    print(json.dumps(out, sort_keys=True))
