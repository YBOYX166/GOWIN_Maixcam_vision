"""Check exact post-route CDC clock membership for the 720p RAW project.

An SRL2 cell name is a placement observation, NOT a metastability certificate.
No external delay, inter-bit data skew or MTBF is inferred from clock arrival.
"""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from decimal import Decimal
import json
import re

from route import select
from stage import TOP,check,put
from report import hashfile

GROUPS={
    "eyes/first/ws1":(4,"core54"),
    "eyes/first/rs1":(4,"cam1_pclk"),
    "eyes/second/ws1":(4,"core54"),
    "eyes/second/rs1":(4,"cam2_pclk"),
    "transport/bridge/w1":(4,"ddrphy_sysclk"),
    "transport/bridge/r1":(4,"core54"),
    "transport/history/ws1":(3,"mac125"),
    "transport/history/rs1":(3,"core54"),
    "transport/history/term1":(128,"mac125")
}
DOM=re.compile(r"<data>(\S+) \([\d.]+MHZ\) \(drive \d+ loads\)"
               r"(?: \(min_rise, max_rise, min_fall, max_fall\))?</data>")
LEAF=re.compile(r">(pipeline/[^<>]+)/CLK \(([-.\d]+), ([-.\d]+), ([-.\d]+), ([-.\d]+)\)</data>")


def cells(net,lab):
    found={}
    groups=dict(GROUPS)
    if lab:
        groups.update({"transport/live/ws1":(5,"mac125"),"transport/live/rs1":(5,"core54"),
                       "transport/live/term1":(128,"mac125")})
    paths={f"pipeline/{group}[{i}]":(group,i,clock)
           for group,(width,clock) in groups.items() for i in range(width)}
    with net.open(encoding="utf8",errors="replace") as src:
        for line in src:
            if not line.startswith("pipeline/") or ";gop" not in line:
                continue
            path,kind=line.strip().split(";",1)
            key=path.rsplit("/",1)[0]
            if lab:
                key=re.sub(r"^pipeline/transport/metric[/.]live/","pipeline/transport/live/",key)
            if key in paths:
                check(key not in found,"duplicate CDC destination")
                found[key]=(path,kind)
    check(found.keys()==paths.keys(),"missing routed CDC destination")
    check(all(t=="gopSRL2" for _,t in found.values()),"check new CDC cell type manually")
    return {node:paths[key] for key,(node,kind) in found.items()},groups


def loads(path,targets,groups):
    clock=None
    inventory={}
    with path.open(encoding="utf8",errors="replace") as src:
        for line in src:
            m=DOM.search(line)
            if m:
                clock=m[1]
                continue
            if ">pipeline/" not in line:
                continue
            m=LEAF.search(line)
            if not m or m[1] not in targets:
                continue
            group,bit,expected=targets[m[1]]
            check(clock==expected,f"{group}[{bit}] wrong domain")
            values=inventory.setdefault(group,{})
            check(bit not in values,"duplicate clock leaf")
            values[bit]=[int(Decimal(x)*1000) for x in m.groups()[1:]]
    summaries={}
    for group,(width,clock) in groups.items():
        values=inventory.get(group,{})
        check(sorted(values)==list(range(width)),f"{group} clock leaves missing")
        # Compare like-for-like min-rise across bits, then max-rise etc.
        # Do not subtract unlike corners or min from max.
        spread=[max(col)-min(col) for col in zip(*values.values())]
        summaries[group]=dict(count=width,clock=clock,rise_min_spread_ps=spread[0],
                              rise_max_spread_ps=spread[1],fall_min_spread_ps=spread[2],
                              fall_max_spread_ps=spread[3])
    return summaries


def evidence(name,lab=False):
    directory,recipe=select(name,lab)
    base=directory/"prj_tasks/pnr_1"
    net=base/"place_route"/(TOP+"_route_optimize.netlist")
    reports={corner:base/"report_timing/report_db"/f"report_clock_network_{corner}.db"
             for corner in ("slow","fast")}
    checksums={}
    for path in [net,*reports.values()]:
        check(path.resolve(strict=True)==path,"redirected evidence")
        checksums[path.relative_to(directory).as_posix()]=hashfile(path)
    targets,groups=cells(net,lab)
    sections={corner:loads(path,targets,groups) for corner,path in reports.items()}
    return directory,dict(profile=recipe["profile"],evidence=checksums,cell_type="gopSRL2",
               clocks=sections,gray_pairs=40 if lab else 30,stable_mailbox_bits=256 if lab else 128,
               expected_domains=dict(Counter(c for _,_,c in targets.values())),
               physical_signoff=False,data_skew_ps=None,mtbf=None)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("--lab",action="store_true",help="synthetic depth only")
    p.add_argument("--save",action="store_true")
    args=p.parse_args()
    dest,data=evidence(args.name,args.lab)
    if args.save:
        out=dest/"routed_cdc.json"
        body=(json.dumps(data,sort_keys=True,indent=2)+"\n").encode()
        if out.exists():
            check(out.read_bytes()==body,"routed clock evidence changed")
        else:
            put(out,body)
    print("PASS",data["gray_pairs"],"Gray pairs plus",data["stable_mailbox_bits"],
          "stable terminal bits",data["expected_domains"])
    for k,stats in data["clocks"].items():
        print(k,"maximum within-group rising-edge spread (ps)",
              max(max(v["rise_min_spread_ps"],v["rise_max_spread_ps"]) for v in stats.values()))
