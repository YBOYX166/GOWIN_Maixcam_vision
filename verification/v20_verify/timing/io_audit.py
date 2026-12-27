"""Inspect the exact PG200 720p DVP pad result and internal PDS evidence.

No network, programming or image generation. External pin timing stays open
until characterized stable windows are available, even with positive budgets.
"""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from contextlib import contextmanager
from fractions import Fraction
import json
import re
from xml.etree import ElementTree as xml

import io_stage
from io_stage import OUT,TOP,check,put,inspect
import board_cdc
import routed_cdc
import rom_audit
import io_guard
import report


@contextmanager
def scoped_reader(module,**bindings):
    """Bind the new input recipe and result directory to existing auditors.

    No other process or source is changed. Only directory/selector/temporary
    file arguments change. All PDS parsers and rejection rules are shared.
    """
    old={key:getattr(module,key) for key in bindings}
    try:
        for key,value in bindings.items():
            setattr(module,key,value)
        yield
    finally:
        for key,value in old.items():
            setattr(module,key,value)


def save(path,result):
    data=(json.dumps(result,sort_keys=True,indent=2)+"\n").encode("ascii")
    check(path.resolve()==path,"evidence alias")
    if path.exists():
        check(path.read_bytes()==data,"evidence changed "+path.name)
    else:
        put(path,data)


def dvp_pins():
    return {f"cam{i}_{k}" for i in (1,2) for k in
            ("href","vsync",*(f"data[{j}]" for j in range(8)))}


def pad_report(directory,recipe,scope="route_opt"):
    check(scope in ("place","route","route_opt"),"unsupported IO report")
    path=directory/"prj_tasks/pnr_1/place_route/report_db"/(scope+"_io_report.db")
    check(path.resolve(strict=True)==path,"indirect pad report")
    tables=xml.parse(path).findall("./table[@id='"+scope+"_io_report']")
    check(len(tables)==1,"missing post-route pad report")
    table=tables[0]
    cols=[v.text for v in table.findall("./column_headers/data")]
    check(len(cols)==len(set(cols)) and set(cols)>={"IO_REGISTER","PORT","DIRECTION",
          "CONSTRAINT","IOSTANDARD","LOC","VCCIO"},"pad report columns")
    rows={}
    for entry in table.findall("./row"):
        values=[v.text for v in entry.findall("data")]
        check(len(values)==len(cols),"pad report shape")
        info=dict(zip(cols,values))
        key=info["PORT"]
        if key not in dvp_pins():
            continue
        check(key not in rows and recipe["pins"][key]==info["LOC"]
              and info["DIRECTION"]=="input" and info["CONSTRAINT"]=="YES" and
              info["IOSTANDARD"]=="LVCMOS25" and info["VCCIO"]=="2.5","pad identity "+key)
        rows[key]={k:info[k] for k in ("LOC","BANK","IO_REGISTER")}
    check(set(rows)==dvp_pins(),"DVP pads missing")
    return dict(pins=rows,post_route_sha256=report.hashfile(path),
                classes=dict(Counter(item["IO_REGISTER"] for item in rows.values())))


def mapped(directory,recipe):
    path=directory/"prj_tasks/pnr_1/device_map"/(TOP+".dmr")
    check(path.resolve(strict=True)==path,"missing map report")
    names=None
    pins={}
    for line in path.read_text(encoding="utf8",errors="replace").splitlines():
        cols=[v.strip() for v in line.split("|")[1:-1]]
        if not cols:
            continue
        if cols[0]=="I/O NAME" and "IO_REGISTER" in cols:
            names=cols
            continue
        if cols[0] not in dvp_pins():
            continue
        check(names and len(cols)==len(names) and cols[0] not in pins,"map columns")
        row=dict(zip(names,cols))
        check(row["I/O DIRECTION"]=="input" and row["IOSTANDARD"]=="LVCMOS25" and
              recipe["pins"][cols[0]]==row["LOC"],"incorrect pad "+cols[0])
        pins[cols[0]]=row["IO_REGISTER"] or "NA"
    check(pins.keys()==dvp_pins(),"incomplete map pins")
    # In build 211867 the DMR may leave IO_REGISTER empty even when each
    # register was explicitly packed. Preserve that observation separately.
    expected={(str(i),str(j),f"cam{i}_"+(f"data_ibuf[{j}]" if j<8 else
                      "href_ibuf" if j==8 else "vsync_ibuf")) for i in (1,2) for j in range(10)}
    logs={}
    for log in (path.parent/"run.log",directory/"steps/map/console.log"):
        if not log.is_file():
            continue
        check(log.resolve()==log,"indirect packing log")
        events=re.findall(r'^I: Flip-Flop "camera(\d)_io/pad_q\[(\d+)\]/opit_\d+" '
                          r'has been packed in "IFF" of IOL "([^/]+)/opit_\d+" success\.',
                          log.read_text(encoding="utf8",errors="replace"),re.M)
        logs[log.relative_to(directory).as_posix()]=dict(sha256=report.hashfile(log),
          packed_events=len(events),correct=(len(events)==len(expected) and set(events)==expected))
    return dict(classes=dict(Counter(pins.values())),pins=pins,sha256=report.hashfile(path),
                pack_logs=logs,packed=len(logs)==2 and all(l["correct"] for l in logs.values()))


def progress(name,scope):
    directory,recipe=inspect(name)
    out=mapped(directory,recipe) if scope=="map" else pad_report(directory,recipe,scope)
    print(scope,"IO register classes",out["classes"])
    if scope=="map" and out["packed"]:
        print("Both device map logs confirm 20 GTP_DFF to IFF placements. Check route report next.")
        return
    if out["classes"]!={"IREGIS":20}:
        print("Review pin assignments",out["pins"])


def aperture(requirements,half):
    # Hypothesis only. At the package, if the preceding falling edge is
    # -Tlow, the following one is +Thigh and the data change is delayed
    # relative to that edge by delta, then hold-Thigh < delta < Tlow-setup.
    # Evaluate Tlow=Thigh=half, rounding both available margins down.
    windows={key:dict(before_ps=int(half//1)-s,after_ps=int(half//1)-h,
                      setup_ps=s,hold_ps=h) for key,(s,h) in requirements.items()}
    check(windows.keys()==dvp_pins(),"incomplete aperture")
    first=min(windows,key=lambda k:windows[k]["before_ps"])
    last=min(windows,key=lambda k:windows[k]["after_ps"])
    return dict(before_ps=windows[first]["before_ps"],after_ps=windows[last]["after_ps"],
                limit_setup=first,limit_hold=last,failed=sorted(k for k,v in windows.items()
                if min(v["before_ps"],v["after_ps"])<=0),pins=windows,
                half_cycle_ps_floor=int(half//1),external_qualified=False)


def window_report(directory,recipe,io):
    check(recipe["settings"]["MODE"]==2 and recipe["synthetic"] is True,
          "only the synthetic fast RGB timing profile is supported")
    pads=pad_report(directory,recipe)
    _,req,tx=io_guard.worksheet({},io)
    return dict(io_pads=pads,rgb_94_4_mhz=aperture(req,Fraction(5_000_000,944)),
                fdc_10416_ps=aperture(req,5208),rgmii_delta_min_ps=max(s for s,h in tx.values()),
                rgmii_delta_max_ps=4000-max(h for s,h in tx.values()),
                setup_ps=io["required_dvp_setup_ps"],hold_ps=io["required_dvp_hold_ps"],
                rigid_assumption="falling launch at pins, zero skew, no duty distortion or uncertainty",
                physical=False,external_qualified=False)


def headline(summary):
    print("IO register classes",summary["io_pads"]["classes"])
    print("DVP required ps",summary["setup_ps"],summary["hold_ps"],
          "RGMII offset window before PHY and board ps",
          summary["rgmii_delta_min_ps"],summary["rgmii_delta_max_ps"])
    for key in ("rgb_94_4_mhz","fdc_10416_ps"):
        arc=summary[key]
        print(key,"zero skew ps",arc["before_ps"],arc["after_ps"],"nonpositive",arc["failed"])


def baseline(name):
    folder,rec=io_stage.lab_timing.inspect_lab(name)
    trial=report.audit(name,True)
    info=window_report(folder,rec,trial["io"])
    headline(info)
    return info


def rom(name,label):
    check(re.fullmatch(r"[a-z][a-z0-9_]{0,18}",label),"readback label")
    work=OUT/(name+"_rom_"+label)
    temp=dict(rom_audit.IVL,TEMP=str(work),TMP=str(work),TMPDIR=str(work))
    with scoped_reader(rom_audit,inspect_lab=inspect,OUT=OUT,IVL=temp):
        if not work.exists():
            rom_audit.readback(name,label)
    src,rec=inspect(name)
    vm=src/"prj_tasks/syn_1/synthesize"/(TOP+"_syn.vm")
    check(work.resolve()==work and vm.resolve()==vm,"ROM alias")
    b=(work/"contents.bin").read_bytes()
    a=json.loads((work/"result.json").read_bytes())
    grid=rom_audit.decode(b,rec["settings"]["GRID_CRC"])
    check(a["physical"] is False and a["stage"]==name and a["synthetic"] is True
          and b==bytes.fromhex((src/"src/nodes.mem").read_text(encoding="ascii")) and
          a["grid_sha256"]==grid and a["netlist_sha256"]==report.hashfile(vm) and
          a["rom_sha256"]==io_stage.digest(b),"ROM mismatch")
    print("Synthesized ROM readback matches",len(b),"bytes")
    return a


def timing(name):
    dest,rec=inspect(name)
    with scoped_reader(report,select=inspect):
        trial=report.audit(name,True)
        save(dest/"audit.json",trial)
        with scoped_reader(io_guard,OUT=OUT):
            blank,req,tx=io_guard.worksheet(*io_guard.external(name,True))
    io_guard.boundaries(blank,req,tx)
    save(dest/"template.json",blank)
    info=window_report(dest,rec,trial["io"])
    info["early_inputs"]={"map":mapped(dest,rec),
                          **{scope:pad_report(dest,rec,scope) for scope in ("place","route")}}
    save(dest/"aperture.json",info)
    print("PIN coverage",blank["evidence"]["issue_counts"])
    print("internal",trial["timing"]["meets"],trial["worst_slacks_ns"])
    print("critical",trial["critical"],"known",trial["only_vendor_ip_and_io_critical"])
    print("resources",trial["resources"],trial["budget"])
    headline(info)
    with scoped_reader(routed_cdc,select=inspect):
        _,routed=routed_cdc.evidence(name,True)
    save(dest/"routed_cdc.json",routed)
    print("post-route clock membership",routed["expected_domains"])
    check(trial["timing"]["meets"] and not trial["pin_issues"] and not trial["automatic"]
          and not trial["missing"] and trial["fixed_pin_count"]==122 and not trial["adm4096"]
          and trial["only_vendor_ip_and_io_critical"]
          and trial["constraint_summary"]["syntax_and_known_io_only"],"timing or coverage failed")
    check(all(trial["budget"].values()),"physical resource budget failed")
    check(info["early_inputs"]["map"]["packed"],"incomplete map-to-IFF evidence")
    check(info["io_pads"]["classes"]=={"IREGIS":20},"unpacked DVP input")
    check(not info["fdc_10416_ps"]["failed"] and not info["rgb_94_4_mhz"]["failed"],
          "nonpositive half-cycle window")
    print("Digital trial only. No external timing closure, qualification or hardware access.")


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("name")
    group=parser.add_mutually_exclusive_group()
    group.add_argument("--baseline",action="store_true")
    group.add_argument("--read-rom",metavar="LABEL")
    group.add_argument("--all",nargs=2,metavar=("PAIR_LABEL","ROM_LABEL"),
                       help="verify one complete synthetic run without compiling or routing")
    group.add_argument("--progress",choices=("map","place","route","route_opt"))
    args=parser.parse_args()
    if args.baseline:
        baseline(args.name)
    elif args.read_rom:
        rom(args.name,args.read_rom)
    elif args.progress:
        progress(args.name,args.progress)
    elif args.all:
        import io_archive
        import io_cdc
        import stream_pair
        pairs,grid=args.all
        check(re.fullmatch(r"[a-z][a-z0-9_]{0,18}",grid) and
              (OUT/(args.name+"_rom_"+grid)/"result.json").is_file(),"existing ROM witness needed")
        io_archive.merge(args.name)
        stream_pair.review(args.name,pairs)
        io_cdc.audit(args.name)
        rom(args.name,grid)
        timing(args.name)
    else:
        timing(args.name)
