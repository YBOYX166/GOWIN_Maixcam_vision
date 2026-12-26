"""Read an OSR3 PDS result. Keep the Guard42 timing and resource thresholds.

This module never starts a tool or writes a constraint. A changed structural
mapping needs review. A missing stage or optimized bit is not silently skipped.
"""
import re

import board19_external as package
import board19_gate as base
import board19_osr2_audit as cells
import board19_osr3_stage as design
from board19_osr2_guard_boundary import exercise
from board19_pins import check, raw, sha


def instance(body, kind, name):
    matches = re.findall(r"^ +(" + kind + r"\w*) +\\?" + name + r" +\(([^;]+)\);", body, re.M)
    check(len(matches) == 1, "missing or duplicated mapped instance " + name)
    module, bindings = matches[0]
    return module, cells.wires(bindings)


def bus(port, stem, dynamic):
    check(port.startswith("{") and port.endswith("}"), "missing vector binding " + stem)
    values = list(reversed(re.split(r",\s*", port[1:-1])))
    check(len(values) == 512, "certificate bus width")
    for index, value in enumerate(values):
        if index in dynamic:
            check(value == f"{stem}[{index}]", "permuted certificate bit")
        else:
            check(value in ("1'b0", "1'bx"), "unexpected nonzero folded certificate bit")


def mailbox(net, queue, regs):
    # The 28 redundant zeros are independently established by the unchanged
    # Guard42 statistics owner: coordinate extension, Z sign and disparity.
    folded = {63, 253, 254, 255} | {i + j for i in (140, 156, 172, 188, 220, 236) for j in range(4)}
    dynamic = set(range(512)) - folded
    check(len(dynamic) == 484, "certificate layout")
    mac_name, mac_ports = instance(queue, "osr3_mac_v19", "mac")
    mac = cells.netlist(net, mac_name)
    cloud, _ = instance(mac, "osr3_xyz12_v19", "cloud")
    payload, ports = instance(mac, "osr3_payload_v19", "payload")
    cells.netlist(net, cloud)
    cells.netlist(net, payload)
    bus(mac_ports["cert"], "cert2", dynamic)
    bus(ports["certificate"], "certificate_q", dynamic)
    captured = cells.regs(mac)
    for name, table in (("terminal", regs), ("cert1", regs), ("cert2", regs), ("certificate_q", captured)):
        found = {int(m[1]) for key in table if (m := re.fullmatch(name + r"\[(\d+)\]", key))}
        check(found == dynamic, "changed register coverage for " + name)
    enables = set()
    for i in dynamic:
        tx, a, b, dest = (f"{stem}[{i}]" for stem in ("terminal", "cert1", "cert2", "certificate_q"))
        cells.expect(regs, tx, "_E", Q=tx, D=f"certificate[{i}]", CLK="nt_clk", CE="commit")
        cells.expect(regs, a, "", Q=a, D=tx, CLK="tx")
        cells.expect(regs, b, "", Q=b, D=a, CLK="tx")
        kind, pins = captured[dest]
        check(kind == "_E" and pins["Q"] == dest and pins["D"] == f"cert[{i}]"
              and pins["CLK"] == "clk" and pins["CE"] not in ("", "1'b0", "1'b1"),
              "MAC certificate capture is not a clock-enabled register")
        enables.add(pins["CE"])
    check(len(enables) == 1, "mixed certificate capture enables")
    return dict(dynamic=len(dynamic), folded=sorted(folded), synchronizers=2 * len(dynamic),
                terminal_predecessors=design.TAIL, fifo_depth=32, skew_ps=None, mtbf_hours=None)


def structure(net):
    core = cells.netlist(net, "contest_path_v9")
    top = cells.netlist(net, "contest_board_v9")
    fifo, _ = instance(core, "osr3_queue_v19", "outq")
    queue = cells.netlist(net, fifo)
    regs = cells.regs(queue)
    cells.gray(regs, 6, ("nt_clk", "R", "rst"), ("tx", "R", "trst"))
    cells.chain(regs, "cable", "nt_led[7]", "tx", "trst")
    _, pacer = instance(queue, "osr3_pacer_v19", "pacer")
    gray_bus = re.sub(r"\s", "", pacer["write_gray"])
    check(gray_bus in ("ws2", "{ws2[5],ws2[4],ws2[3],ws2[2],ws2[1],ws2[0]}"),
          "pacing uses an incomplete or first-stage pointer")
    for eye, cam in enumerate(("cam_a", "cam_b"), 1):
        name, _ = instance(core, "camera_lines_v9", cam)
        cells.gray(cells.regs(cells.netlist(net, name)), 5,
                   (f"nt_cam{eye}_pclk", "C", "reset"), ("nt_clk", "R", "rst"))
    board = cells.regs(top)
    reset = board["rst_sync[0]"][1]["P"]
    cells.chain(board, "rst_sync", "1'b0", "nt_clk", reset, "P")
    for key, (kind, pins) in board.items():
        if key.startswith("rst_sync_copy"):
            check(kind == "_P" and pins["P"] == reset and pins["D"] == "rst_sync[1]"
                  and pins["CLK"] == "nt_clk", "reset fanout")
    for name, out, src, clk in (("rp", "prst", reset, "pix"), ("rt", "trst", reset, "tx"),
                                 ("rc1", "cr1", "rst", "nt_cam1_pclk"), ("rc2", "cr2", "rst", "nt_cam2_pclk")):
        kind, ports = instance(core if name.startswith("rc") else top, "reset_v8", name)
        pin = clk if clk.startswith("nt_cam") else "clk"
        check(ports == {"rst": out, "arst": src, pin: clk}, "reset source " + name)
        release = cells.regs(cells.netlist(net, kind))
        cells.chain(release, "s", "1'b0", pin, "arst", "P")
        cells.expect(release, "s[3]", "_P", Q="rst", D="s[2]", CLK=pin, P="arst")
    for name, source in (("vis", "live"), ("ovl", "overflow[0]"), ("ovr", "overflow[1]")):
        cells.chain(board, name, source, "nt_clk", "rst_sync[2]")
    view = cells.regs(cells.netlist(net, "contest_view_v11"))
    for name, source, clk, rst in (("a_sync", "ack", "nt_clk", "rst"), ("p_sync", "pub", "pix", "prst"),
                                    ("bar", "bars", "pix", "prst")):
        cells.chain(view, name, source, clk, rst)
    pairs = cells.regs(cells.netlist(net, "pair_timestamp_v6"))
    for i in (1, 2):
        cells.chain(pairs, f"hs{i}", f"nt_cam{i}_href", "nt_clk", "rst_sync[2]")
        cells.chain(pairs, f"s{i}_sync", f"cam{i}_vs_tog_async", "nt_clk", "rst_sync[2]")
    cells.chain(cells.regs(cells.netlist(net, "latency_uart_v9")), "sync", "nt_uart_rx", "nt_clk", "rst", "S")
    cells.chain(cells.regs(cells.netlist(net, "hdmi_guard_tx")), "q", "quiet", "tx", "trst")
    control = cells.regs(cells.netlist(net, "hdmi_guard_v15"))
    for name, src, dest in (("st", "snap", "st[2]"), ("qt", "muted", "report[48]"),
                            ("pt", "applied", "report[51]")):
        cells.chain(control, name, src, "nt_clk", "rst", destination=dest)
    modes = cells.regs(cells.netlist(net, "hdmi_guard_pixels"))
    for i in range(3):
        prior = f"choose[{i}]"
        for j in (1, 2):
            dst = f"s{j}[{i}]"
            cells.expect(modes, dst, "_R", Q=dst, D=prior, CLK="pix", R="prst")
            prior = dst
    io = [cells.wires(m.group()) for m in re.finditer(r"GTP_IOBUF\b[^;]+;", top)]
    od = {p["IO"]: p["T"] for p in io if p.get("I") == "1'b0"}
    check(len(io) == 7 and set(od) == {"hd_scl", "hd_sda", "i2c_scl[1]", "i2c_scl[2]",
                                       "i2c_sda[1]", "i2c_sda[2]"} and len(set(od.values())) == 6,
          "changed open-drain I/O")
    return dict(gray_dvp=40, gray_tx=24, mailbox=mailbox(net, queue, regs),
                release_stages=[3, 4, 4, 4, 4], open_drain=6, physical_skew_ps=None)


def resources(ror):
    table = {}
    for kind, instance_name in (("osr3_queue_v19", "outq"), ("osr3_mac_v19", "mac"),
                                ("osr3_xyz12_v19", "cloud"), ("osr3_payload_v19", "payload")):
        matches = [s.split("|") for s in ror.splitlines() if f"{instance_name}({kind})" in s]
        check(len(matches) == 1, "missing routed module " + kind)
        lut, ff, lutm, apm = map(int, matches[0][2:6])
        drm = float(matches[0][6])
        check(lut > 0 and ff > 0 and lutm == 0, "unexpected mapped implementation of " + kind)
        table[kind] = dict(lut=lut, ff=ff, lutm=lutm, apm=apm, drm=drm)
    xyz = table["osr3_xyz12_v19"]
    check(xyz["apm"] > 0 and xyz["drm"] == 0 and table["osr3_queue_v19"]["drm"] > 0,
          "XYZ arithmetic or payload RAM missing")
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
    image = project / base.BIT
    bgr = read(project / base.BGR)
    check("version 2025.2 " in bgr and "Generating Programming File done." in bgr
          and f'The bitstream file is "{image.as_posix()}"' in bgr
          and image.stat().st_size == (design.PARENT / base.BIT).stat().st_size > 10000
          and all(p.stat().st_mtime_ns < image.stat().st_mtime_ns for p in (
              *(project / "src").iterdir(), *(project / design.panel.NAME).iterdir(), project / "assembly.json",
              project / "tools.json", project / base.REPORT, project / base.ROUTED)), "stale or foreign image")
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
    pads, cdc = base.pads(net.decode("ascii")), structure(net)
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
                transport=resources(ror), review=critical, warnings=warnings, unconstrained=warnings["inputs"],
                delays=delays, windows_ps=windows, video=base.check_video(project), hashes=hashes)


def envelope(project, sta):
    """Bind signed package constraints to the exact new .rtr, never the old route."""
    timing = base.timing.read(project / base.REPORT)
    check(sha(raw(project / base.REPORT)) == sta["hashes"][base.REPORT.as_posix()], "routed table changed")
    pins = package.package(project, sta)
    data = package.sta.extract(timing, {"clocks": sta["clocks"]})
    check(data["summary"] == sta["windows_ps"], "package summary differs from STA")
    outputs = {clk: {c: package.output(data, clk, c) for c in package.sta.CORNERS} for clk in ("pix74", "mac125")}
    dvp, worst = {}, {}
    for eye, lanes in package.sta.DVP.items():
        for name in lanes:
            values = {c: data["dvp"][eye][c]["per_port"][name] for c in package.sta.CORNERS}
            dvp[name] = dict(ball=pins[name], clock=eye + "_pclk", corners=values,
                             setup_ps=max(v["setup_ps"] for v in values.values()),
                             hold_ps=max(v["hold_ps"] for v in values.values()))
        worst[eye] = {key: max(dvp[p][key] for p in lanes) for key in ("setup_ps", "hold_ps")}
    mdio = {c: package.management(timing, c) for c in package.sta.CORNERS}
    check(all(min(v["before_board_and_uncertainty_ps"].values()) > 0 for v in mdio.values()),
          "no positive MDIO budget")
    result = dict(run=project.name, bit_sha256=sta["hashes"][base.BIT.as_posix()], period_ps=12755,
                  report=sta["hashes"][base.REPORT.as_posix()], specs=package.SPECS, controls=design.BUS,
                  dvp=dvp, worst=worst, outputs=outputs, mdio=mdio, physical_measurement=False, external_pass=None)
    return dict(route=result, template=package.form(result), boundary=exercise(result))
