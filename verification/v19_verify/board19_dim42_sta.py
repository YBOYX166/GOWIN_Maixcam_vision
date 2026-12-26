"""Read-only Dim42 sign-off. Same clock, board and package checks as Guard42."""
import mmap
import re

import board19_dim42_stage as design
import board19_gate as base
import board19_osr2_audit as cells
from board19_osr3_sta import envelope
from board19_pins import check, raw, sha


def changed_modules(net, source):
    # The previous bitfile, copied synthesis or an unchanged controller cannot
    # be used as the Dim42 implementation. Check the affected instances too.
    path = design.PARENT/base.VM
    check(path.resolve(strict=True) == path, "indirect rollback netlist")
    original, current = {}, {}
    with path.open("rb") as fd, mmap.mmap(fd.fileno(), 0, access=mmap.ACCESS_READ) as prior:
        check(sha(prior) == source["sta"]["hashes"][base.VM.as_posix()], "rollback netlist changed")
        for block in ("exposure_meter_v10", "ov5640_dual_init_sync"):
            original[block] = sha(cells.netlist(prior, block).encode("ascii"))
            current[block] = sha(cells.netlist(net, block).encode("ascii"))
            check(original[block] != current[block], "unchanged mapped " + block)
    return dict(rollback=original, candidate=current)


def resources(report):
    table = {}
    for module, instance in (("exposure_meter_v10", "meter"), ("ov5640_dual_init_sync", "u_init"),
                             ("contest_queue_v10", "outq"), ("osr2_mac_v19", "mac/tx"),
                             ("osr2_xyz10_v19", "cloud")):
        rows = [line.split("|") for line in report.splitlines() if f"{instance}({module})" in line]
        check(len(rows) == 1 and rows[0][1].strip() == f"+ {instance}({module})", "missing " + module)
        lut, ff, lutm, apm = map(int, rows[0][2:6])
        drm = float(rows[0][6])
        check(lut > 0 and ff > 0 and lutm == 0, "unmapped " + module)
        table[module] = dict(lut=lut, ff=ff, lutm=lutm, apm=apm, drm=drm)
    xyz = table["osr2_xyz10_v19"]
    check(xyz["apm"] > 0 and xyz["drm"] == 0 and table["contest_queue_v10"]["drm"] > 0,
          "XYZ10 arithmetic or OSR2 payload RAM missing")
    return table


def implementation(project):
    prior = base.parent()
    source = design.reference()
    files = [project / path for path in (*base.STA_FILES, base.BGR, base.BIT, "compiler.err")]
    hashes = {p.relative_to(project).as_posix(): sha(raw(p)) for p in files}
    check(len(hashes) == 11 and hashes[base.BIT.as_posix()] not in (design.IMAGE, base.PARENT_BIT)
          and hashes["src/io_v8.fdc"] == source["sta"]["hashes"]["src/io_v8.fdc"]
          and raw(project / "build.once") == b"", "wrong physical inputs, build marker or image")
    read = base.timing.read
    log, status = read(project / "build.log"), read(project / "status.log")
    check(re.findall(r"^GBE_V9_PLACE_SEED (\d+)\s*$", log, re.M) == [project.name[-1]]
          and re.findall(r"^GBE_V9_COMPLETE\s*$", log, re.M) and not re.search(r"^E:|Adm-4096", log, re.M)
          and len(status.splitlines()) == 2 and status.splitlines()[0].endswith(" START " + project.name)
          and status.splitlines()[1].endswith(" DONE " + project.name), "incomplete placement or seed mismatch")
    check(not raw(project/"compiler.err").strip() and log.count("GBE_V9_COMPLETE") == 1,
          "compiler stderr or duplicate completion")
    image = project / base.BIT
    bgr = read(project / base.BGR)
    check("version 2025.2 " in bgr and "Generating Programming File done." in bgr
          and f'The bitstream file is "{image.as_posix()}"' in bgr
          and image.stat().st_size == (design.PARENT / base.BIT).stat().st_size > 10000
          and all(p.stat().st_mtime_ns < image.stat().st_mtime_ns for p in (
              *(project / "src").iterdir(), *(project / design.panel.NAME).iterdir(), project / "assembly.json",
              project / "tools.json", project / base.REPORT, project / base.ROUTED,
              project / "build.once", design.folder(project, "receipts") / "inputs.json")), "stale or foreign image")
    rtr, ror, snr = (read(project / name) for name in (base.REPORT, base.ROUTED, base.SUMMARY))
    check(all(key in rtr for key in ("version 2025.2 ", "PG2L200H", "FBB676", "Speed Grade  : -6", base.TOP,
                                     "Timing Models: Production", "All Constraints Met")), "timing model or part")
    fdc = read(project / "src/io_v8.fdc")
    rates = dict(base.timing.RATE, cam1_pclk=1000 / 12.755, cam2_pclk=1000 / 12.755)
    clocks, use, met = base.timing.sta(rtr, ror, base.timing.CLOCKS, rates)
    worst = base.timing.worst(rtr)
    reset = base.asynchronous(rtr)
    check(met and len(clocks) == 5 and sum(len(v["checks"]) for v in clocks.values()) == 30 and len(reset) == 8
          and all(abs(worst[k]["slack"] - clocks[k]["wns"]) <= .0011 for k in clocks), "clock or reset failure")
    check(use["lut"] <= 119850 and use["lutm"] == 0 and use["grid"] <= 332 and 363 <= use["apm"] <= 518,
          "Guard42 resource budget exceeded")
    layout, pins = base.panel(log, snr, ror), base.package(project, fdc, ror)
    net = raw(project / base.VM)
    pads, cdc = base.pads(net.decode("ascii")), cells.structure(net)
    gray = base.queue(project)
    check(gray["count"] == 24 and gray["netlist"] == hashes[base.VM.as_posix()]
          and cdc["gray_dvp"] == 40 and cdc["gray_tx"] == 24 and cdc["mailbox"]["dynamic"] == 484
          and cdc["od_tristates"] == 6, "incomplete Gray, timestamp, pad or mailbox checks")
    mapped = changed_modules(net, source)
    critical = [s for s in log.splitlines() if re.match(r"^(?:E:|C: DRC-|W: Adm-40(?:88|96))", s)]
    check("Adm-4096" not in snr and all(s.startswith("C: DRC-2024:") and "u_init/u_i2c/sda_tri[0]" in s
                                        and "i2c_master.v" in s for s in critical), "unreviewed DRC or memory")
    warnings = cells.warnings(raw(project / "build.log"))
    previous = cells.warnings(design.pinned(design.PARENT / "build.log", source["sta"]["hashes"]["build.log"]))
    delays = {k: len(re.findall("^" + k + r"\s", fdc, re.M)) for k in ("set_input_delay", "set_output_delay")}
    check(warnings["inputs"] == previous["inputs"] == prior["sta"]["unconstrained"]
          and warnings["outputs"] == previous["outputs"] and delays == prior["sta"]["delays"],
          "external constraint scope changed")
    windows = base.timing.extract(rtr, dict(clocks=clocks))["summary"]
    check(min(windows["video_if_rising_before_ps"], windows["video_if_rising_after_ps"]) > 0
          and windows["rgmii_required_delay_above_ps"] < windows["rgmii_required_delay_below_ps"],
          "no conditional output sampling window")
    check(hashes == {p.relative_to(project).as_posix(): sha(raw(p)) for p in files}, "implementation changed")
    return dict(internal_pass=True, external_pass=None, seed=int(project.name[-1]), clocks=clocks, worst=worst,
                resets=reset, resources=use, pin_table=pins, layout=layout, ddr=pads, cdc=cdc,
                transport=resources(ror), gray=gray, changed_modules=mapped, review=critical, warnings=warnings, unconstrained=warnings["inputs"],
                delays=delays, windows_ps=windows, video=base.check_video(project), hashes=hashes)


