"""Audit the routed digital fixture. Never treats a build log as a timing pass."""
import argparse
from collections import Counter
import hashlib
import json
import re

from chain import CLOCKS, DUT, OUT, SEED, files, verify_stage
from run import require, sha, write


def checksum(p):
    digest = hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda: f.read(1 << 18), b""):
            digest.update(block)
    return digest.hexdigest()


def rates(rtr):
    summary = {}
    for clock, ns in CLOCKS.items():
        pattern = (r"^ *" + re.escape(clock) + r"\s+([\d.]+) MHz\s+([\d.]+) MHz"
                   r"\s+([\d.]+)\s+([\d.]+)\s+([+\d.-]+)\s*$")
        row = re.findall(pattern, rtr, re.M)
        require(len(row) == 1, "Fmax row " + clock)
        target, fmax, period, minimum, slack = map(float, row[0])
        require(abs(ns-period) < .0001 and abs(1000/ns-target) < .002, "changed clock " + clock)
        summary[clock] = dict(request_mhz=target, fmax_mhz=fmax, period_ns=period,
                              critical_ns=minimum, slow_wns_ns=slack, checks={})
    meets = "All Constraints Met" in rtr
    for corner in ("Slow", "Fast"):
        for kind in ("Setup", "Hold", "Minimum Pulse Width"):
            label = f"{kind} Summary({corner} Corner):"
            require(label in rtr, "missing check " + label)
            block = rtr.split(label, 1)[1].split("====", 1)[0]
            for clock in CLOCKS:
                regex = rf"^ *{clock}\s+(?:{clock}\s+)?([+\d.-]+)\s+([+\d.-]+)\s+(\d+)\s+(\d+)\s*$"
                rows = re.findall(regex, block, re.M)
                require(len(rows) == 1, "clock row " + label + clock)
                wns, tns, vio, ends = rows[0]
                row = dict(slack_ns=float(wns), total_negative_ns=float(tns),
                           violations=int(vio), endpoints=int(ends))
                summary[clock]["checks"][corner+" "+kind] = row
                require(row["endpoints"] > 0, "empty endpoint list")
                meets &= row["slack_ns"] >= 0 and not row["violations"] and not row["total_negative_ns"]
    for block in re.split(r"^Startpoint\s*:", rtr, flags=re.M)[1:]:
        if not re.search(r"Path Type\s*:\s*max \(slow corner\)", block):
            continue
        group = re.search(r"Path Group\s*:\s*(\S+)", block)
        if group is None or group[1] not in summary:
            continue
        cell = summary[group[1]]
        end = re.search(r"Endpoint\s*:\s*(\S+)", block)
        depth = re.search(r"Logic Levels:\s*(\d+)", block)
        slack = re.search(r"Slack\s*\(\w+\)\s*([+\d.-]+)", block)
        if end and depth and slack:
            point = dict(launch=block.splitlines()[0].strip(), capture=end[1],
                         levels=int(depth[1]), slack_ns=float(slack[1]))
            if "worst" not in cell or cell["worst"]["slack_ns"] > point["slack_ns"]:
                cell["worst"] = point
    for clock, row in summary.items():
        require(abs(row["checks"]["Slow Setup"]["slack_ns"]-row["slow_wns_ns"]) <= .0011
                and "worst" in row and abs(row["worst"]["slack_ns"]-row["slow_wns_ns"]) <= .0011,
                "timing path vs summary " + clock)
        meets &= row["fmax_mhz"] >= row["request_mhz"]
    return summary, meets


def utilization(ror):
    def amount(key, expected):
        rows = re.findall(r"^\|\s*\+?\s*" + re.escape(key) + r"\s*\|\s*(\d+)\s*\|", ror, re.M)
        require(len(rows) == expected, "usage row " + key)
        return sum(map(int, rows))

    total = dict(physical_lut=amount("LUT", 2), logic_lut=amount("LUT as Logic", 2),
                 lutm=amount("LUT as Memory", 1), ff=amount("FF", 2),
                 drm_grid=amount("DRM(grid)", 1), apm=amount("APM", 1))
    require(total["apm"] >= 363 and total["physical_lut"] >= 70000 and total["drm_grid"] >= 280,
            "missing matching logic")
    expected = ("hd_ingress_v20", "hd_depth_path_v20", "sgm_5path_wta_fused", "zncc11_refine_v6",
                "ccl_3d_locator", "osh4_stream_v20", "osh4_mac_v20")
    blocks = {}
    for module in expected:
        rows = [s.split("|") for s in ror.splitlines() if "(" + module + ")" in s]
        require(len(rows) == 1, "missing or ambiguous hierarchy " + module)
        lut, ff, lutm, apm = map(int, rows[0][2:6])
        drm = float(rows[0][6])
        require(lut and ff, "empty hierarchy " + module)
        blocks[module] = dict(lut=lut, ff=ff, lutm=lutm, apm=apm, drm=drm)
    require(blocks["zncc11_refine_v6"]["apm"] >= 360 and blocks["hd_ingress_v20"]["drm"] > 0
            and blocks["osh4_stream_v20"]["drm"] > 0, "wrong physical blocks")
    return total, blocks


def audit(d):
    profile = verify_stage(d)
    manifest = json.loads((d / "sources.json").read_bytes())
    require((manifest["top"], manifest["seed"], manifest["clocks"]) == (DUT, SEED, CLOCKS),
            "unexpected timing profile")
    syn, pnr = d/"prj_tasks/syn_1/synthesize", d/"prj_tasks/pnr_1"
    paths = [d/"route.log", d/"impl.tcl", syn/(DUT+".snr"), pnr/"place_route"/(DUT+".ror"),
             pnr/"report_timing"/(DUT+".rtr"), syn/"constraint_check.ccr"]
    signed = paths+[d/"sources.json", d/"route.tcl", d/"src/hd.fdc", syn/(DUT+"_syn.vm"),
                    pnr/"place_route"/(DUT+"_prr_route_optimize.prt")]
    require(all(p.resolve(strict=True) == p for p in signed), "indirect report input")
    log, tcl, snr, ror, rtr, ccr = [p.read_text(encoding="utf8", errors="replace") for p in paths]
    require(len(re.findall(r"^HD20 DIGITAL PNR COMPLETE\s*$", log, re.M)) == 1
            and not re.search(r"^E:", log, re.M), "PDS did not finish")
    require(all(token in rtr for token in ("version 2025.2 ", "PG2L200H", "FBB676",
                                          "Speed Grade  : -6", DUT, "Timing Models: Production")),
            "report top, model, version or device")
    require("build 211867" in tcl and "PG2L200H -speedgrade -6 -package FBB676" in tcl
            and re.search(r"gplace_seed\s+" + str(SEED) + r"\b", tcl)
            and "route_optimize" in tcl and "report_timing" in tcl, "PDS options or seed")
    resolved = {m for m in re.findall(r'^add_(?:design|constraint) "([^"]+)"', tcl, re.M)}
    require(resolved == {(d/"src"/k).as_posix() for k in manifest["sources"]}, "wrong build sources")
    require("Found 0 error(s), 0 critical warning(s), 0 warning(s)" in ccr, "constraint syntax")
    summary, meets = rates(rtr)
    usage, hierarchy = utilization(ror)
    fdc = (d/"src/hd.fdc").read_text()
    pins = dict(re.findall(r"define_attribute \{p:([^}]+)\} \{PAP_IO_LOC\} \{([^}]+)\}", fdc))
    actual = [s.split("|") for s in signed[-1].read_text().splitlines()]
    routed = {row[4]: row[0] for row in actual if len(row) >= 7 and row[6] == "YES"}
    require(len(pins) == 23 and routed == pins, "fixed clock or DVP pad mismatch")
    if profile != "reference":
        require("(hd_grid_guard_v20)" in ror, "window guard not present")
    memory = all("Adm-4096" not in text for text in (log, snr, ror, rtr)) and usage["lutm"] == 0
    drc = [s for s in log.splitlines() if re.match(r"^(?:C: DRC-|W: Adm-4088)", s)]
    warnings = Counter(re.findall(r"^[WC]: ([A-Za-z]+-\d+):", log, re.M))
    delays = {code: sorted(set(re.findall(code + r": Port '([^']+)'", log)))
              for code in ("Timing-4086", "Timing-4087")}
    within = usage["physical_lut"] <= 119850 and usage["drm_grid"] <= 332 and usage["apm"] <= 518
    return dict(synthetic=True, seed=SEED, top=DUT, profile=profile,
                fixed_pins=pins, automatic_port_count=sum(1 for row in actual
                                                         if len(row) >= 7 and row[6] == "NO"),
                bitstream=False, external_io_pass=None,
                internal_timing=meets, no_lutm_or_adm4096=memory, legacy_resource_budget=within,
                digital_only_pass=meets and memory and not drc, drc=drc,
                resources=usage, blocks=hierarchy, clocks=summary, warnings=warnings,
                external_ports=delays, evidence={p.relative_to(d).as_posix(): checksum(p) for p in signed})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--stage", default="chain")
    cli.add_argument("--save", action="store_true")
    args = cli.parse_args()
    require(re.fullmatch(r"[a-zA-Z0-9_]{1,32}", args.stage), "run name")
    target = OUT/args.stage
    require(target.resolve() == target, "indirect run")
    result = audit(target)
    report = json.dumps(result, sort_keys=True, indent=2, allow_nan=False)+"\n"
    print(report)
    dest = target/"timing.json"
    if args.save:
        write(dest, report)
    if dest.exists():
        require(report == dest.read_text(), "evidence changed")
    changed = [name for name, body in files(verify_stage(target)).items()
               if checksum(target/"src"/name) != sha(body)]
    if changed:
        print("Current sources differ from the frozen run", changed)
    require(result["digital_only_pass"], "review timing, memory and DRC status")
