"""Review a completed isolated PG200 RAW route, including package timing.

No serial or network access. A clean internal timing report does not certify
the camera, board delays, PHY delay strap or DDR training.
"""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
import csv
from decimal import Decimal
from hashlib import sha256
import json
import re

from route import select
from stage import check, TOP, put

REQUIRED = {"clk_27m":37.037, "core54":18.5185, "mac125":8.,
            "cam1_pclk":10.416, "cam2_pclk":10.416, "ddrphy_sysclk":8.}
CORNERS = ("Slow","Fast")
LANES = [f"txd[{i}]" for i in range(4)]+["txctl"]


def hashfile(path):
    h=sha256()
    with path.open("rb") as f:
        for piece in iter(lambda:f.read(1<<20),b""):
            h.update(piece)
    return h.hexdigest()


def clocks(text, required=REQUIRED):
    rates={}
    for row in re.findall(r"^ *(\w+)\s+([\d.]+) MHz\s+([\d.]+) MHz\s+([\d.]+)\s+([\d.]+)\s+([-+\d.]+)\s*$",text,re.M):
        name=row[0]
        check(name not in rates,"duplicate performance row")
        target,fmax,period,critical,margin=map(float,row[1:])
        rates[name]=dict(target_mhz=target,fmax_mhz=fmax,period_ns=period,
                         critical_ns=critical,margin_ns=margin)
    check(all(n in rates and abs(rates[n]["period_ns"]-p)<=.0011
              for n,p in required.items()),"missing or changed clocks")
    summary={}
    meets="All Constraints Met" in text
    for corner in CORNERS:
        for typ in ("Setup","Hold","Minimum Pulse Width","Recovery","Removal","Skew"):
            tag=f"{typ} Summary({corner} Corner):"
            if typ in ("Skew","Recovery","Removal") and tag not in text:
                continue
            check(text.count(tag)==1,"corner summary "+tag)
            block=text.split(tag,1)[1].split("====",1)[0]
            rows={}
            regex=r"^ *(\w+)(?:\s+(\w+))?\s+([+\d.-]+)\s+([+\d.-]+)\s+(\d+)\s+(\d+)\s*$"
            for line in block.splitlines():
                m=re.fullmatch(regex,line)
                if not m:
                    check(not re.search(r"\d\s+\d+\s+\d+\s*$",line),"unparsed clock row "+line[:60])
                    continue
                src,dst,wns,tns,vio,ends=m.groups()
                name=src if not dst or src==dst else src+"->"+dst
                check(name not in rows,"duplicate timing pair "+name)
                rows[name]=dict(slack_ns=float(wns),negative_ns=float(tns),
                                violations=int(vio),endpoints=int(ends))
                meets &= float(wns)>=0 and not float(tns) and not int(vio)
            if typ in ("Setup","Hold","Minimum Pulse Width"):
                check(all(n in rows and rows[n]["endpoints"] for n in required),
                      "empty required paths "+tag)
            summary[corner+" "+typ]=rows
    for k in required:
        row=rates[k]
        check(abs(row["margin_ns"]-summary["Slow Setup"][k]["slack_ns"])<=.0011,
              "setup vs performance mismatch "+k)
        meets &= row["fmax_mhz"]>=row["target_mhz"]
    worst={}
    for block in re.split(r"^Startpoint\s*:",text,flags=re.M)[1:]:
        info=re.search(r"Path Type\s*:\s*(max|min) \((slow|fast) corner\)",block)
        group=re.search(r"Path Group\s*:\s*(\S+)",block)
        end=re.search(r"Endpoint\s*:\s*(\S+)",block)
        slack=re.search(r"Slack\s*\(\w+\)\s*([+\d.-]+)",block)
        levels=re.search(r"Logic Levels:\s*(\d+)",block)
        if not (info and group and end and slack):
            continue
        k=f"{info[2]} {info[1]} {group[1]}"
        if k not in worst or worst[k]["slack_ns"]>float(slack[1]):
            worst[k]=dict(launch=block.splitlines()[0].strip(),capture=end[1],
                          levels=int(levels[1]) if levels else None,slack_ns=float(slack[1]))
    return dict(rates=rates,checks=summary,worst=worst,meets=meets)


def resource(text,lab=False):
    def amount(key, count):
        rows=re.findall(r"^\|\s*\+?\s*"+re.escape(key)+r"\s*\|\s*(\d+)\s*\|",text,re.M)
        check(len(rows)==count,"usage "+key)
        return sum(map(int,rows))
    used=dict(physical_lut=amount("LUT",2),logic_lut=amount("LUT as Logic",2),
              lutm=amount("LUT as Memory",1),ff=amount("FF",2),
              drm_grid=amount("DRM(grid)",1),apm=amount("APM",1))
    parts={}
    for line in text.splitlines():
        cells=line.split("|")
        if len(cells)<8:
            continue
        modules=r"osh4_\w+|hd_ingress_v20|hd_sensor_v20|phy_v8|ddr3_test"
        if lab:
            modules+=r"|hd_\w+|sgm_\w+|zncc\w+|ad_census\w+|remap_bilinear\w*|log2_q16\w*|ccl_3d_locator"
        m=re.search(r"\(("+modules+r")\)",cells[1])
        if not m:
            continue
        key=cells[1].strip()
        lut,ff,lutm,apm=map(int,cells[2:6])
        parts[key]=dict(lut=lut,ff=ff,lutm=lutm,apm=apm,drm=float(cells[6]))
    return used,parts


def pin_rows(text, tag):
    check(text.count(tag)==1, "missing I/O report "+tag)
    section=text.split(tag,1)[1].splitlines()
    separators=[i for i,line in enumerate(section) if re.fullmatch("-{40,}",line.strip())]
    check(len(separators)>=3 and separators[1]<12,"unexpected I/O report")
    out={}
    for row in section[separators[1]+1:separators[2]]:
        m=re.fullmatch(r"(\w+)\s+(\w+(?:\[\d+\])?)\s+([-.\d]+)\s+\(([rf])\)\s+(SLOW|FAST)\s+"
                       r"([-.\d]+)\s+\(([rf])\)\s+(SLOW|FAST)(?:\s+(\w+))?",row.strip())
        if not m:
            check(not re.search(r"\b(?:cam[12]_|tx)",row),"unhandled active I/O pin")
            continue
        ref,port,a,e,c,b,f,d,clk=m.groups()
        key=(clk or ref,port,c)
        check(key not in out and c==d,"duplicate or mixed I/O corner")
        out[key]=(int(Decimal(a)*1000),int(Decimal(b)*1000),e+f,ref)
    return out


def envelopes(text):
    inputs=pin_rows(text,"Input Ports Setup/Hold")
    outputs=pin_rows(text,"Output Ports Clock-to-out")
    dvp={}
    net={}
    for corner in ("SLOW","FAST"):
        for eye in ("cam1","cam2"):
            pins=[f"{eye}_data[{k}]" for k in range(8)]+[eye+"_href",eye+"_vsync"]
            cells={p:inputs[eye+"_pclk",p,corner] for p in pins}
            check(all(x[2:]==("rr",eye+"_pclk") for x in cells.values()),"DVP capture edge")
            dvp[corner+" "+eye]=dict(setup_ps=max(x[0] for x in cells.values()),
                                     hold_ps=max(x[1] for x in cells.values()),pins=cells)
        ports={p:outputs["mac125",p,corner] for p in ["txc"]+LANES}
        check(all(x[0]>=x[1] and x[3]=="clk_27m" for x in ports.values()),"RGMII launch clock")
        clk_max,clk_min=ports["txc"][:2]
        low=max(ports[p][0]-clk_min for p in LANES)
        high=min(4000+ports[p][1]-clk_max for p in LANES)
        net[corner]=dict(delay_above_ps=low,delay_below_ps=high,pins=ports)
    return dict(dvp=dvp,rgmii=net,external_qualified=False,
                required_dvp_setup_ps=max(v["setup_ps"] for v in dvp.values()),
                required_dvp_hold_ps=max(v["hold_ps"] for v in dvp.values()),
                rgmii_delay_above_ps=max(v["delay_above_ps"] for v in net.values()),
                rgmii_delay_below_ps=min(v["delay_below_ps"] for v in net.values()))


def constraints(text):
    info=re.findall(r"Found (\d+) error\(s\), (\d+) critical warning\(s\), (\d+) warning\(s\), "
                    r"out of (\d+) constraint\(s\)",text)
    check(len(info)==1,"constraint report summary")
    errors,critical,count,total=map(int,info[0])
    warnings=Counter(re.findall(r"\bW: (ConstraintEditor-\d+):",text))
    locations=dict(re.findall(r"ConstraintEditor-4040: .*?Port p:(\S+) has been placed at location "
                              r"(\w+), whose type is share pin\.",text))
    omissions=Counter(re.findall(r"ConstraintEditor-4042: Port 'p:\S+' lacks attribute '(\w+)'",text))
    recognized=(not errors and not critical and sum(warnings.values())==count and
        set(warnings)<={"ConstraintEditor-4040","ConstraintEditor-4042"} and
        len(locations)==warnings["ConstraintEditor-4040"] and
        all(k.startswith("mem_") or (k=="rstn_out" and v=="G25") for k,v in locations.items()) and
        sum(omissions.values())==warnings["ConstraintEditor-4042"] and
        set(omissions)<={"BUS_KEEPER","PAP_IO_DRIVE","PAP_IO_SLEW"})
    return dict(errors=errors,critical=critical,count=count,total=total,
                codes=warnings,shared_pins=locations,missing_attributes=omissions,
                syntax_and_known_io_only=recognized)


def physical_review(defaults,log):
    current=None
    pads={}
    for line in defaults.splitlines():
        match=re.fullmatch(r"Port 'p:([^']+)':",line)
        if match:
            current=match[1]
            check(current not in pads,"duplicate pad defaults")
            pads[current]={}
        elif line and current:
            cell=re.fullmatch(r"(\w+) is set to default value: (\w+),",line)
            check(cell and cell[1] not in pads[current],"unknown pad default")
            pads[current][cell[1]]=cell[2]
    check(pads and all(pads.values()),"missing pad defaults")
    delays={key:sorted(set(re.findall(key+r": Port '([^']+)'",log)))
            for key in ("Timing-4086","Timing-4087")}
    collision=sorted(set(re.findall(r"Adm-4097: .*?The dual port DRM (\S+) may mismatch",log)))
    reductions=sorted(re.findall(r"^C: Sdm-3003: \[.*/src/([^/]+?)\(line number: \d+\)\] "
                           r"Reduce accumulator (\S+) size from (\d+) to (\d+)\.",log,re.M))
    ignored=len(re.findall(r"^W: Sdm-2008: The attribute named ASYNC_REG ",log,re.M))
    return dict(defaults=pads,external_delay_missing=delays,
                async_reg_ignored=ignored,ram_collision_review=collision,
                reduced_counters=reductions,io_pass=None,ddr_training_pass=None)


def audit(name,lab=False):
    d,m=select(name,lab)
    syn=d/"prj_tasks/syn_1/synthesize"
    pnr=d/"prj_tasks/pnr_1"
    paths=[d/"route.log",d/"impl.tcl",syn/(TOP+".snr"),pnr/"place_route"/(TOP+".ror"),
           pnr/"report_timing"/(TOP+".rtr"),syn/"constraint_check.ccr",
           pnr/"place_route"/(TOP+"_prr_route_optimize.prt")]
    defaults=pnr/"place_route/ports_defalut_attribute.txt"
    signed=paths+[d/"route.tcl",d/"assembly.json",d/"src/pg200.fdc",syn/(TOP+"_syn.vm"),
                  d/"pressure.csv",defaults]
    if lab:
        signed.append(d/"src/nodes.mem")
    check(all(p.resolve(strict=True)==p for p in signed),"missing or redirected evidence")
    log,tcl,snr,ror,rtr,ccr,prt=[p.read_text(encoding="utf8",errors="replace") for p in paths]
    check(len(re.findall(r"^OSH4 PG200 OFFLINE PNR FINISHED\s*$",log,re.M))==1
          and not re.search(r"^E:",log,re.M),"incomplete PDS run")
    check(all(k in rtr for k in ("version 2025.2 ","PG2L200H","FBB676","Speed Grade  : -6",
                                  TOP,"Timing Models: Production")),"device or release")
    check("PG2L200H -speedgrade -6 -package FBB676" in tcl and
          re.search(r"gplace_seed\s+"+str(m["seed"])+r"\b",tcl) and
          "route_optimize" in tcl and "report_io_datasheet" in tcl and
          "gen_bit_stream" not in tcl,"wrong PDS recipe")
    imported=set(re.findall(r'^add_(?:design|constraint) "([^"]+)"',tcl,re.M))
    check(imported=={(d/"src"/k).as_posix() for k in [*m["sources"],"pg200.fdc"]},
          "wrong sources")
    usage,blocks=resource(ror,lab)
    timing=clocks(rtr)
    pins=envelopes(rtr)
    ports=[x.split("|") for x in prt.splitlines()]
    fixed={x[4]:x[0] for x in ports if len(x)>=7 and x[6]=="YES"}
    autos=[x[4] for x in ports if len(x)>=7 and x[6]=="NO"]
    pin_issues={k:dict(plan=m["pins"].get(k),actual=fixed.get(k))
                for k in set(fixed)|set(m["pins"]) if fixed.get(k)!=m["pins"].get(k)}
    warnings=Counter(re.findall(r"^[WC]: ([A-Za-z]+-\d+):",log,re.M))
    critical=Counter(re.findall(r"^C: ([A-Za-z]+-\d+):",log,re.M))
    check_sources=("hd_ingress_v20","hd_sensor_v20","osh4_ddr_bridge_v20","osh4_history_v20",
                   "osh4_mac_v20","phy_v8","ddr3_test")
    if lab:
        check_sources+=("osh4_mux_v20","osh4_grid_boot_v20","osh4_grid_rom_v20",
                        "hd_depth_path_v20","sgm_5path_wta_fused","zncc11_refine_v6",
                        "osh4_stream_v20","osh4_stream_v20_1","remap_bilinear","hd_grid_guard_v20",
                        "ad_census7_omni","ccl_3d_locator")
    missing=[k for k in check_sources if not any("("+k+")" in item for item in blocks)]
    issues=constraints(ccr)
    physical=physical_review(defaults.read_text(errors="replace"),log)
    with (d/"pressure.csv").open(encoding="ascii") as f:
        observations=list(csv.DictReader(f))
    check(observations,"missing pressure log")
    free=[int(v["phys_mib"]) for v in observations]
    memory=dict(steps=len(free),minimum_physical_mib=min(free),
                minimum_commit_mib=min(int(v["commit_mib"]) for v in observations),
                under_1536_mib=sum(v<1536 for v in free))
    result=dict(profile=m["profile"],device="PG2L200H-6 FBB676",seed=m["seed"],physical=False,
                sccb_dual_only=m.get("dual_only",False),constraint_summary=issues,
                memory=memory,sensor=m["sensor"],physical_review=physical,
                bitstream=False,fixed_pin_count=len(fixed),pin_issues=pin_issues,automatic=autos,
                warnings=warnings,critical=critical,resources=usage,hierarchy=blocks,missing=missing,
                adm4096=sum(s.count("Adm-4096") for s in (log,snr,ror,rtr)),timing=timing,
                io=pins,constraint_check="Found 0 error(s), 0 critical warning(s), 0 warning(s)" in ccr,
                evidence={p.relative_to(d).as_posix():hashfile(p) for p in signed})
    result["internal_only"]=bool(timing["meets"] and issues["syntax_and_known_io_only"] and
        not (critical or pin_issues or autos or missing or result["adm4096"]))
    result["digital_gate"]=bool(not lab and result["internal_only"] and result["constraint_check"]
                                and not usage["lutm"])
    if lab:
        result["synthetic"]=True
        result["budget"]=dict(lut_within_75=usage["physical_lut"]*4<=159800*3,
                              drm_grid_within_80=usage["drm_grid"]*5<=415*4,
                              apm_within_70=usage["apm"]*10<=740*7)
        synthesis={}
        for key,tag in [("lut","LUTs:"),("ff","Registers:"),("drm_equivalent","DRMs ="),
                        ("apm","APMs ="),("ports","I/O ports =")]:
            n=re.search(r"^Total "+re.escape(tag)+r"\s+([\d.]+) of",snr,re.M)
            check(n,"synthesis summary missing "+key)
            synthesis[key]=float(n[1])
        check("Total Latches: 0" in snr and synthesis["ports"]==122,"synthesis I/O or latch")
        result["synthesis"]=synthesis
        elapsed=[int(v["elapsed"]) for v in observations]
        result["memory"].update(
            last_observation_seconds=elapsed[-1],
            longest_sample_gap_seconds=max((b-a for a,b in zip(elapsed,elapsed[1:])),default=0),
            smallest_cap_mib=min(int(v["cap_mib"]) for v in observations),
            largest_cap_mib=max(int(v["cap_mib"]) for v in observations))
    # Record what is left for the board owner. Vendor defaults and vendor
    # counter reductions stay visible and never turn digital_gate green.
    result["only_vendor_ip_and_io_critical"]=bool(
        critical==Counter({"Sdm-3003":2,"ConstraintEditor-2022":1}) and
        physical["reduced_counters"]==[
            ("ips2l_ddrphy_data_slice_wrcal_v1_10.vp","delay_cnt","4","2"),
            ("ips2l_mcdq_dcp_buf_v1_2.vp","cnt","7","6")])
    result["worst_slacks_ns"]={kind:min(v["slack_ns"] for v in rows.values())
                               for kind,rows in timing["checks"].items() if rows}
    return result


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("--lab",action="store_true",help="synthetic measurement workload")
    p.add_argument("--save",action="store_true")
    args=p.parse_args()
    info=audit(args.name,args.lab)
    if args.save:
        path=select(args.name,args.lab)[0]/"audit.json"
        body=(json.dumps(info,sort_keys=True,indent=2)+"\n").encode("utf8")
        if path.exists():
            check(path.read_bytes()==body,"report drift")
        else:
            put(path,body)
    print({k:info[k] for k in ("digital_gate","internal_only","resources","critical","memory","missing","automatic",
                               "pin_issues","fixed_pin_count","constraint_check","adm4096")})
    print("clocks",info["timing"]["rates"])
    print("I/O",{k:v for k,v in info["io"].items() if k not in ("dvp","rgmii")})
    print("all internal timing",info["timing"]["meets"],info["worst_slacks_ns"])
    print("only vendor IP and I/O critical",info["only_vendor_ip_and_io_critical"])
    if args.lab:
        print("synthesis",info["synthesis"],"physical budgets",info["budget"])
        print("NO RELEASE: synthetic workload, use only to assess placement and timing")
        check(info["timing"]["meets"] and not info["missing"] and not info["automatic"]
              and not info["pin_issues"] and not info["adm4096"],"lab timing or coverage failed")
    elif not info["digital_gate"]:
        raise SystemExit("BLOCKED: strict release requires clean timing, constraints, pins, "
                         "critical warnings, source coverage, Adm-4096 and LUTM. "
                         "See the fields above for the unresolved checks.")
