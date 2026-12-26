"""Create one isolated OSR3_DIM42 seed-1 project or verify one read-only.

The only writers are stage() and the separately invoked route script.
No discovery, programming, simulation, evidence sealing or parent modification.
The later preflight owns the gate, benches and any host software identities.
"""
import argparse
from datetime import datetime
import json
from pathlib import Path
import re

import board19_dim42_stage as dim
import board19_osr3_stage as tx
import mix42_source as mix
from board19_osr3_stage import (
    ASSEMBLY, BASE, BIT, BRIDGE, BUS, CONTROL, CORE, IMAGE, MINGW, OSS, OUT, PARENT,
    PDS, PINS, RECEIPT, STEADY, STREAM, constraints, dump, panel, pinned, reference,
    ADDED, BYTES, COUNT, HIGH, LAST_PIXELS, MAC, PACK, PERIOD, PIXELS, QUEUE, TAIL, XYZ,
)
from board19_pins import change, check, create, raw, sha

HERE = Path(__file__).resolve().parent
ROUTE = HERE / "route_mix42.ps1"
OSR3_RUN = "osr3_guard42_20261227_032309_436737_s1"
DIM42_RUN = "dim42_20261227_001748_039529_s1"
OSR3, DIM42 = OUT / OSR3_RUN, OUT / DIM42_RUN
OSR3_ASSEMBLY = "6d4e7e2852a5c2a6cd305ef9ddc25d148cbf92ea7b362191398e4620a80395c1"
DIM42_ASSEMBLY = "d835f640e6c1eed5fe58588c21fed957155dfb085cfd1c28405bf9367177c64c"
OSR3_RECEIPT = "9532443ebee4f2787046160ba0b2244e7e366b9b7d5158a9c2504bb52ef09e4a"
DIM42_RECEIPT = "7029804736620d8265c85dc1501314a81744b1249ee04567e94e25cb25538daa"
OSR3_IMAGE = "9f5cbd881bed37135c87235d8d48a61071cc2ea94a038f7c96cc33ca4d2ac521"
DIM42_IMAGE = "8fa4cb35fe7cac211231ec30c5bc3a494a67af954194f11e85718ee1733578fe"
TOOLCHAIN = "01a10942d87a9b645dfc492ee3e75d341a53e2c9431a18f9255df3a2826274e7"
FIRMWARE, VERSION = "OSR3_DIM42", mix.VERSION
ENGINE, INIT, PROFILE, METER = mix.ENGINE, mix.INIT, mix.PROFILE, mix.METER
TRIAL_SOURCE = mix.TRIAL_SOURCE
WIRE = dict(receiver_mode="OSR3", version=5, calibration_epoch=99, raw_pixel_crc_stride=7,
            samples=288, tail_samples=192, pairs_per_slot=144, tail_pairs=96,
            packet_count=1067, xyz_slots=12792, slot_ticks=2592, high_water=26)
KINDS = ("logic", "io", "pins", "stream", "receipts")


def run_path(name):
    check(isinstance(name, str) and re.fullmatch(r"mix42_[0-9]{8}_[0-9]{6}_[0-9]{6}_s1", name),
          "expected mix42_YYYYMMDD_hhmmss_ffffff_s1")
    project = OUT / name
    check(project.resolve() == project, "redirected MIX42 path")
    return project


def folder(project, kind):
    check(project == run_path(project.name) and kind in KINDS, "unexpected MIX42 evidence root")
    target = OUT / ("board19_mix42_" + kind + "_" + project.name[len("mix42_"):])
    check(target.resolve() == target, "redirected MIX42 evidence")
    return target


def tools():
    # The camera tool array includes Yosys as well as the entire transport set.
    current = dim.tools()
    check(sha(dump(current)) == TOOLCHAIN, "MIX42 toolchain differs from the approved parents")
    return current


def tool_check(project):
    check(project == run_path(project.name), "unexpected MIX42 project")
    check(pinned(project/"tools.json", TOOLCHAIN) == dump(tools()), "MIX42 toolchain drift")
    return TOOLCHAIN


def scripts():
    # Explicit allowlist: siblings added for an independent gate or receiver
    # must not mutate either old source lock or this source-only snapshot.
    result = tx.scripts()
    for name, value in dim.scripts().items():
        check(result.get(name, value) == value, "parents disagree about a verifier")
        result[name] = value
    for path in (Path(__file__).resolve(), HERE/"mix42_source.py", HERE/"bank42_source.py", ROUTE):
        check(path.name not in result, "MIX42 generator alias")
        result[path.name] = sha(raw(path))
    return result


def _parent(owner, root, assembly, receipt, image):
    """Validate only immutable source-stage inputs and sealed parent metadata.

    Do not run old preflights. Some re-elaborate into a parent evidence folder.
    The old implementation evidence is provenance, never new timing credit.
    """
    check(root == owner.run_path(root.name), "unexpected parent path")
    docs = owner.folder(root, "receipts")
    qual = json.loads(pinned(docs/"qualification.json", receipt))
    manifest = json.loads(pinned(root/"assembly.json", assembly))
    check(qual["run"] == manifest["run"] == root.name and qual["source"] == assembly
          and qual["tools"] == manifest["toolchain"] and qual["firmware"] == manifest["firmware"]
          and qual["protocol"] == manifest["receiver_mode"] and qual["version"] == manifest["version"]
          and qual["external_pass"] is None and qual["physical"] is False and qual["programmed"] is False
          and qual["sha"] == image == qual["sta"]["hashes"][BIT.as_posix()]
          and qual["sta"]["internal_pass"] is True and qual["sta"]["external_pass"] is None
          and qual["sta"]["seed"] == manifest["seed"] == 1 and qual["sta"]["resources"]["grid"] == 327
          and manifest["guard42"] is True and manifest["constraints"] == panel.PROFILE
          and manifest["parent"] == BASE and manifest["parent_source"] == ASSEMBLY
          and manifest["parent_receipt"] == RECEIPT and manifest["rollback_sha"] == IMAGE,
          "unexpected parent provenance")
    pinned(root/BIT, image)
    inputs = json.loads(pinned(docs/"inputs.json", qual["inputs"]))
    package = json.loads(pinned(docs/"package.json", qual["package"]))
    check(inputs["run"] == package["route"]["run"] == root.name
          and inputs["assembly"] == assembly and inputs["tools"] == qual["tools"]
          and inputs["physical"] is False and inputs["external_pass"] is None
          and package["route"]["bit_sha256"] == image and package["route"]["external_pass"] is None,
          "parent evidence chain mismatch")
    check(owner.verify(root) == manifest, "changed parent assembly")
    return manifest, json.loads(pinned(root/"tools.json", manifest["toolchain"]))


def _move_profile(data, origin, target):
    old = (origin/"src").as_posix().encode("ascii")
    new = (target/"src").as_posix().encode("ascii")
    check(old != new and new not in data, "ambiguous profile relocation")
    out = change(data, old, new, 2)
    check(old not in out and change(out, new, old, 2) == data, "non-reversible profile relocation")
    return out


def _normalize(root, manifest):
    files = {name: pinned(root/"src"/name, identity) for name, identity in manifest["hdl"].items()}
    files[PROFILE] = _move_profile(files[PROFILE], root, PARENT)
    return files


def parents():
    """Three read-only byte maps, using the common Guard42 profile for comparison."""
    tr, a = _parent(tx, OSR3, OSR3_ASSEMBLY, OSR3_RECEIPT, OSR3_IMAGE)
    dr, b = _parent(dim, DIM42, DIM42_ASSEMBLY, DIM42_RECEIPT, DIM42_IMAGE)
    check(tr["firmware"] == "OSR3_GUARD42" and all(tr[k] == v for k, v in WIRE.items())
          and dr["firmware"] == "OSR2_DIM42" and dr["experiment"] == dim.VERSION
          and dr["trial_source"] == mix.CAMERA_SOURCE and dr["gain_q4"] == [248, 372]
          and dr["max_exposure_q4"] == 15680 and dr["toolchain"] == TOOLCHAIN,
          "wrong packet or exposure policy")
    old = dict(b, digests=dict(b["digests"]))
    check(old["digests"].pop("yosys.exe") and old == a, "different tools across parents")
    base, banked, camera = dim.baseline(), _normalize(OSR3, tr), _normalize(DIM42, dr)
    dim.validate_edits(base, camera)
    return base, banked, camera


def source(project, tool_digest=None):
    check(project == run_path(project.name), "unexpected MIX42 project root")
    check(tool_digest is None or tool_digest == TOOLCHAIN, "unexpected tool digest")
    base, banked, camera = parents()
    files = mix.transform(base, banked, camera, tx)
    files[PROFILE] = _move_profile(files[PROFILE], PARENT, project)
    check({k for k in banked if banked[k] != files[k]} == {PROFILE, ENGINE, INIT}
          and files["io_v8.fdc"] == raw(panel.PARENT/"src/io_v8.fdc"),
          "unexpected change after relocation")
    manifest = dict(run=project.name, seed=1, firmware=FIRMWARE, experiment=VERSION,
                    parent=OSR3_RUN, parent_source=OSR3_ASSEMBLY, parent_receipt=OSR3_RECEIPT,
                    rollback_sha=OSR3_IMAGE, camera_parent=DIM42_RUN, camera_source=DIM42_ASSEMBLY,
                    camera_receipt=DIM42_RECEIPT, camera_sha=DIM42_IMAGE, camera_experiment=dim.VERSION,
                    common_parent=BASE, common_source=ASSEMBLY, common_receipt=RECEIPT,
                    trial_source=TRIAL_SOURCE, guard42=True, bank42=True, dim42=True,
                    gain_q4=[248, 372], max_exposure_q4=15680, hdl=mix.hashes(files),
                    sources=scripts(), toolchain=TOOLCHAIN, constraints=panel.PROFILE,
                    experimental=True, programmed=False, external_pass=None, **WIRE)
    return files, manifest


def verify(project):
    """Reconstruct both derivations from sealed parents without temporary files."""
    check(project == run_path(project.name), "unexpected MIX42 verification root")
    data = pinned(project/"tools.json", TOOLCHAIN)
    files, manifest = source(project, sha(data))
    check(raw(project/"assembly.json") == dump(manifest), "changed MIX42 assembly")
    for root, expected in ((project/"src", files), (project/panel.NAME, constraints())):
        check(root.resolve(strict=True) == root and {p.name: raw(p) for p in root.iterdir()} == expected,
              "extra, changed or redirected MIX42 design input")
    return manifest


def _empty(project):
    check(project == run_path(project.name) and not project.exists()
          and not any(folder(project, kind).exists() for kind in KINDS),
          "MIX42 project or evidence already exists")


def stage(seed=1):
    check(type(seed) is int and seed == 1, "MIX42 fixes placement seed 1")
    project = run_path(f"mix42_{datetime.now():%Y%m%d_%H%M%S_%f}_s1")
    _empty(project)
    current = dump(tools())
    files, manifest = source(project, sha(current))
    profile = constraints()
    _empty(project)
    project.mkdir()
    for root, items in ((project/"src", files), (project/panel.NAME, profile)):
        root.mkdir()
        for name, data in items.items():
            create(root/name, data)
    create(project/"tools.json", current)
    create(project/"assembly.json", dump(manifest))
    check(verify(project) == manifest and tool_check(project) == manifest["toolchain"],
          "MIX42 changed during staging")
    return project.name


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--stage", type=int, choices=[1])
    action.add_argument("--verify")
    args = parser.parse_args()
    if args.stage:
        print(stage(args.stage))
    else:
        root = run_path(args.verify)
        check(verify(root)["toolchain"] == tool_check(root), "toolchain drift")
        print(root.name)
