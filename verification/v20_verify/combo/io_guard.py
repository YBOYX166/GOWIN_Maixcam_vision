"""Audit PDS external coverage and compare measured pin windows, in integer ps.

No calls to PDS, instruments, network, serial or board. A blank worksheet has
no assumed pin delays. A successful numerical comparison is never a release.
"""
from argparse import ArgumentParser
from copy import deepcopy
import json
import re
from xml.etree import ElementTree as xml

from report import LANES, audit, hashfile
from stage import OUT, TOP, check, put


def external(name, lab):
    report = audit(name, lab)
    d = OUT/name
    saved = d/"audit.json"
    check(saved.resolve() == saved and
          json.loads(saved.read_bytes()) == json.loads(json.dumps(report)),
          "rerun report.py --save. The PDS evidence has changed")
    base = d/"prj_tasks/pnr_1/report_timing"
    summary = base/"report_db/check_timing_summary.db"
    exc = base/(TOP+"_exception.rtr")
    check(summary.resolve() == summary and exc.resolve() == exc, "redirected timing evidence")
    counts = {}
    warnings = report["physical_review"]["external_delay_missing"]
    codes = {"no_input_delay":"Timing-4086", "no_output_delay":"Timing-4087"}
    for row in xml.parse(summary).findall("./table/row"):
        key, num = (v.text for v in row.findall("data"))
        check(key not in counts, "repeated timing summary row")
        counts[key] = int(num)
        if key in codes:
            pins = [v.text for v in row.findall("./table_container/table/row/row/data")]
            check(len(pins) == int(num) and sorted(pins) == warnings[codes[key]],
                  "PDS log and XML disagree on "+key)
    known = {"no_clock", "virtual_clock", "no_input_delay", "no_output_delay",
             "unexpandable_clocks", "partial_input_delay", "partial_output_delay",
             "io_min_max_delay_consistency", "input_delay_assigned_to_clock",
             "loops", "latch_loops", "latchs"}
    check(counts.keys() == known, "review new PDS coverage rows")
    raw = exc.read_text(encoding="utf8", errors="replace")
    listed = re.findall(r"^Startpoint\s*:\s*(\S+)[^\n]*\nEndpoint\s*:\s*(\S+)",raw,re.M)
    check(listed and all(a.startswith("u_ddr3_ip/") and b.startswith("u_ddr3_ip/")
                         or a == "rstn" and b.split("/")[0] in
                         {"boots","stream_reset","eth_reset","ddr_reset"}
                         for a,b in listed), "review changed exception examples")
    # The exception report lists examples only. The FDC still separates
    # entire asynchronous domains. This is not CDC coverage.
    evidence = dict(worksheet=1, audit_sha256=hashfile(saved),
                    io_summary_sha256=hashfile(summary), exception_sha256=hashfile(exc),
                    issue_counts=counts, listed_exception_paths=len(listed),
                    sensor_mode=report["sensor"]["mode"], synthetic=lab)
    return evidence,report["io"]


def worksheet(identity, io):
    need = {}
    for eye in io["dvp"].values():
        for pin, (setup,hold,edge,ref) in eye["pins"].items():
            check(ref == pin[:4]+"_pclk" and edge == "rr", "unexpected PCLK edge")
            old = need.get(pin,[-10**6,-10**6])
            need[pin] = [max(old[0],setup),max(old[1],hold)]
    check(len(need) == 20, "must cover two HREF, VSYNC and both byte buses")
    # Largest clock-to-output minus smallest, pairing only like corners.
    # The hold bound is relative to the *next* transmit edge.
    tx = {}
    for key in LANES:
        ports = [g["pins"] for g in io["rgmii"].values()]
        tx[key] = [max(p[key][0]-p["txc"][1] for p in ports),
                   max(p["txc"][0]-p[key][1] for p in ports)]
    check(max(s for s,h in need.values()) == io["required_dvp_setup_ps"] and
          max(h for s,h in need.values()) == io["required_dvp_hold_ps"] and
          max(s for s,h in tx.values()) == io["rgmii_delay_above_ps"] and
          4000-max(h for s,h in tx.values()) == io["rgmii_delay_below_ps"],
          "pin envelope does not match the audited PDS summary")
    return dict(evidence=identity,
                dvp={pin:dict(stable_before=None,stable_after=None,uncertainty=None)
                     for pin in need},
                rgmii={pin:dict(offset_min=None,offset_max=None,short_half=None,
                                setup=None,hold=None,uncertainty=None) for pin in tx}),need,tx


def compare(blank, need, tx, given):
    check(given.keys() == blank.keys() and
          json.dumps(given["evidence"],sort_keys=True) ==
          json.dumps(blank["evidence"],sort_keys=True),"foreign build or altered timing evidence")
    slack = {}
    for group in ("dvp","rgmii"):
        check(given[group].keys() == blank[group].keys(), "missing or unknown pin")
        for pin,v in given[group].items():
            check(v.keys() == blank[group][pin].keys() and
                  all(type(k) is int and 0 <= k < 10**6 for k in v.values()) and
                  v["uncertainty"] > 0, "incomplete ps measurements for "+pin)
            if group == "dvp":
                s,h = need[pin]
                margin = v["stable_before"]-s, v["stable_after"]-h
            else:
                s,h = tx[pin]
                check(v["offset_min"] <= v["offset_max"] and 0 < v["short_half"] <= 4000,
                      "invalid RGMII range for "+pin)
                margin = (v["offset_min"]-s-v["setup"],
                          v["short_half"]-h-v["offset_max"]-v["hold"])
            slack[pin] = [x-v["uncertainty"] for x in margin]
    return dict(margin_ps=slack, positive=all(min(m)>0 for m in slack.values()),
                physical_release=False)


def boundaries(blank, need, tx):
    # Exact +/- one picosecond comparator tests only. Never persist these
    # mathematical extrema in a blank worksheet or substitute them for data.
    data = deepcopy(blank)
    for pin,(s,h) in need.items():
        # Some input arcs have a negative hold requirement. Keep measured
        # intervals non-negative even for this synthetic -1 ps test case.
        trim = max(1,1-min(s,h))
        data["dvp"][pin].update(stable_before=s+trim+1,stable_after=h+trim+1,uncertainty=trim)
    for pin,(s,h) in tx.items():
        data["rgmii"][pin].update(offset_min=s+3,offset_max=4000-h-3,short_half=4000,
                                  setup=1,hold=1,uncertainty=1)
    initial = compare(blank,need,tx,data)
    check(initial["positive"] and all(m == [1,1] for m in initial["margin_ps"].values()),
          "unexpected positive-margin boundary")
    for group,fields in (("dvp",("stable_before","stable_after")),
                         ("rgmii",("offset_min","offset_max"))):
        for pin,v in data[group].items():
            for k,field in enumerate(fields):
                for amount in (1,2):
                    change = amount if field == "offset_max" else -amount
                    v[field] += change
                    out = compare(blank,need,tx,data)
                    check(not out["positive"] and out["margin_ps"][pin][k] == 1-amount,
                          "zero or negative margin accepted")
                    v[field] -= change
    # Missing measurements, mismatched reports, invalid units and implausible
    # offsets must fail before the numerical comparison.
    def reject(trial):
        try:
            compare(blank,need,tx,trial)
        except AssertionError:
            return
        raise AssertionError("malformed observations accepted")
    reject(blank)
    stale = deepcopy(data)
    stale["evidence"]["audit_sha256"] = "unknown"
    reject(stale)
    for key,value in (("short_half",4001),("offset_min",9000),("uncertainty",0),
                      ("setup",False),("hold",0.25)):
        bad = deepcopy(data)
        bad["rgmii"]["txctl"][key] = value
        reject(bad)
    missing = deepcopy(data)
    del missing["dvp"]["cam2_href"]
    reject(missing)


def no_duplicates(items):
    obj = dict(items)
    check(len(items) == len(obj), "repeated worksheet field")
    return obj


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("stage")
    p.add_argument("--lab",action="store_true")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--new",help="new worksheet subfolder name")
    group.add_argument("--evaluate",help="existing worksheet subfolder, containing observations.json")
    args = p.parse_args()
    blank,need,tx = worksheet(*external(args.stage,args.lab))
    boundaries(blank,need,tx)
    print("PDS witness",blank["evidence"]["issue_counts"],
          "exception examples",blank["evidence"]["listed_exception_paths"])
    print("PASS 25 pin comparator boundaries. No physical release.")
    target = args.new or args.evaluate
    if target is not None:
        d = OUT/target
        check(re.fullmatch(r"window_[a-z0-9_]{1,24}",target) and d.resolve() == d, "folder name")
        if args.new:
            d.mkdir()
            put(d/"template.json",(json.dumps(blank,indent=2,sort_keys=True)+"\n").encode())
        else:
            path = d/"observations.json"
            check(path.resolve() == path and path.stat().st_size < 65536, "invalid observations")
            result = compare(blank,need,tx,json.loads(path.read_bytes(),object_pairs_hook=no_duplicates))
            print(json.dumps(result,indent=1))
            check(result["positive"], "non-positive pin margin")
