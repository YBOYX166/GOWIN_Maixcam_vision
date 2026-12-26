"""Independent routed evidence for the OSR3 transport plus DIM42 sensor controller."""
import json
import mmap
import re

import board19_gate as base
import board19_mix42_stage as mix
import board19_osr2_audit as cells
import board19_osr3_sta as bank
import board19_dim42_sta as dim
from board19_pins import check, raw, sha


def controllers(report):
    table = {}
    for module, name in (("exposure_meter_v10", "meter"), ("ov5640_dual_init_sync", "u_init")):
        key = "+ " + name + "(" + module + ")"
        rows = [s.split("|") for s in report.splitlines() if key in s]
        check(len(rows) == 1 and len(rows[0]) >= 7 and rows[0][1].strip() == key,
              "missing or ambiguous controller " + name)
        lut, ff, lutm, apm = map(int, rows[0][2:6])
        check(lut > 0 and ff > 0 and lutm == 0, "unmapped controller " + name)
        table[module] = dict(lut=lut, ff=ff, lutm=lutm, apm=apm, drm=float(rows[0][6]))
    return table


def fresh(project, sealed, image, summary):
    check(raw(project/"compiler.err") == b"" and raw(project/"build.once") == b""
          and len(re.findall(rb"^GBE_V9_COMPLETE\s*$", raw(project/"build.log"), re.M)) == 1,
          "compiler error or ambiguous run")
    born, start, made = (q.stat().st_mtime_ns for q in (sealed, project/"build.once", image))
    check(sealed.resolve(strict=True) == sealed and born < start < made
          and all(start <= (project/k).stat().st_mtime_ns < made
                  for k in (base.SUMMARY, base.VM, base.ROUTED, base.REPORT)),
          "placement must follow this input seal")
    check(summary["internal_pass"] is True and summary["external_pass"] is None
          and summary["seed"] == 1 and len(summary["clocks"]) == 5 and len(summary["resets"]) == 8
          and sum(len(c["checks"]) for c in summary["clocks"].values()) == 30
          and summary["resources"]["grid"] <= 332 and summary["resources"]["lutm"] == 0
          and summary["hashes"][base.BIT.as_posix()] == sha(raw(image))
          and summary["hashes"][base.BIT.as_posix()] not in
          (mix.OSR3_IMAGE, mix.DIM42_IMAGE, mix.IMAGE, base.PARENT_BIT),
          "wrong device, image, clock, reset or resource envelope")


def implementation(project, inputs):
    summary = bank.implementation(project)
    fresh(project, inputs, project/base.BIT, summary)
    ror = raw(project/base.ROUTED)
    check(sha(ror) == summary["hashes"][base.ROUTED.as_posix()], "changed resource summary")
    summary["controllers"] = controllers(base.timing.read(project/base.ROUTED))
    path = project/base.VM
    check(path.resolve(strict=True) == path, "indirect netlist")
    # Compare to both the common ancestor and the transport-matched Guard42
    # build. Counting cells cannot prove the new branch was synthesized.
    prior = json.loads(mix.pinned(mix.tx.folder(mix.OSR3, "receipts")/"qualification.json", mix.OSR3_RECEIPT))
    vm = base.VM.as_posix()
    previous = mix.OSR3/base.VM
    check(previous.resolve(strict=True) == previous, "redirected parent netlist")
    with path.open("rb") as src, mmap.mmap(src.fileno(), 0, access=mmap.ACCESS_READ) as net:
        check(sha(net) == summary["hashes"][vm], "new mapped design drift")
        changed = dim.changed_modules(net, mix.reference())
    with previous.open("rb") as src, mmap.mmap(src.fileno(), 0, access=mmap.ACCESS_READ) as net:
        check(sha(net) == prior["sta"]["hashes"][vm], "original transport design drift")
        before = {name: sha(cells.netlist(net, name).encode("ascii")) for name in summary["controllers"]}
    check(before.keys() == changed["candidate"].keys()
          and all(before[k] != changed["candidate"][k] for k in before), "unchanged camera logic")
    summary["changed_modules"] = dict(changed, transport_parent=before)
    boundary = bank.envelope(project, summary)
    # BUS characterizes only unchanged open-drain owners, not the sensor
    # policy or board timing. No measured external delay is supplied here.
    check(boundary["route"]["controls"] == mix.BUS and boundary["boundary"]["external_pass"] is None
          and boundary["boundary"]["applied"] is False, "unexpected external pass or control bus")
    boundary["control_scope"] = "unchanged I2C and MDIO owners only"
    check(all(sha(raw(project/k)) == v for k, v in summary["hashes"].items()),
          "implementation changed while reading package evidence")
    return summary, boundary
