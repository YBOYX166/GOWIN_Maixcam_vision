"""Refuse recorder A/B comparisons if anything else changed in the RTL recipes.

Only synthetic PDS projects are accepted. No staging, routing or writes.
"""
from argparse import ArgumentParser
import json

from lab_timing import inspect_lab
from stage import check, digest, TOP
from packed import HISTORY, BANK


def same_inputs(before, after):
    da,a=inspect_lab(before)
    db,b=inspect_lab(after)
    check("recorder" not in a and b["recorder"]["write_depth"]==256,"recorder order")
    check(a["settings"]["BUILD_ID"]!=b["settings"]["BUILD_ID"],"ambiguous board identity")
    # Only the byte-identical eye, sensor, SGM, remap, CRC, packet, PLL,
    # pinout, RGMII and controller sources are counted as exact matches.
    files=a["sources"]
    check(files.keys()|{BANK}==b["sources"].keys(),"source list")
    top,rom=TOP+".v","osh4_grid_rom_v20.v"
    changed={f for f,h in files.items() if h!=b["sources"][f]}
    check(changed=={HISTORY,top,rom},"not an isolated A/B")
    for name in ("sgm_5path_wta_fused.v","zncc11_refine_v6.v",
                 "ad_census7_omni.v","remap_bilinear.v",
                 "osh4_pipeline_v20.v","osh4_stream_v20.v"):
        check(name in files and name not in changed,"core file missing or modified: "+name)
    clean=lambda m:{k:v for k,v in m.items() if k not in (
        "sources","recipe_sha256","tcl_hash","recorder","settings")}
    settings=lambda m:{k:v for k,v in m["settings"].items() if k!="BUILD_ID"}
    check(clean(a)==clean(b) and settings(a)==settings(b),"board, algorithms or thresholds")
    ca=(da/"src"/top).read_bytes()
    cb=(db/"src"/top).read_bytes()
    literal=lambda m:("BUILD_ID=32'h%08x" % m["settings"]["BUILD_ID"]).encode()
    check(ca.count(literal(a))==1 and ca.replace(literal(a),literal(b))==cb,"top logic changed")
    path=lambda d:(d/"src/nodes.mem").as_posix().encode()
    ra=(da/"src"/rom).read_bytes()
    rb=(db/"src"/rom).read_bytes()
    check(ra.count(path(da))==1 and ra.replace(path(da),path(db))==rb,"ROM port logic")
    check((da/"src/nodes.mem").read_bytes()==(db/"src/nodes.mem").read_bytes(),"node table")
    check((da/"src/pg200.fdc").read_bytes()==(db/"src/pg200.fdc").read_bytes(),"constraints")
    source_seal=digest(json.dumps({f:h for f,h in files.items() if f not in changed},
                                  sort_keys=True,separators=(",",":")).encode("ascii"))
    return da,db,dict(identical=len(files)-len(changed),seal=source_seal,seed=a["seed"],
                      exact_grid=a["rom_hash"],timing_only=True)


def post(da,db):
    from report import audit
    from board_cdc import audit as check_net
    from routed_cdc import evidence
    out=[]
    for path in (da,db):
        name=path.name
        observed=audit(name,True)
        net=check_net(name,True)
        _,clocks=evidence(name,True)
        rom=path.with_name(name+"_rom_check")
        check(rom.resolve()==rom,"ROM witness")
        test=json.loads((rom/"result.json").read_bytes())
        check(test["netlist_sha256"]==net["net_sha256"] and test["stage"]==name,
              "post-synthesis memory model changed")
        check(not observed["missing"] and not observed["automatic"] and
              not observed["pin_issues"] and observed["adm4096"]==0,"missing paths or mapping errors")
        locators={k:v for k,v in observed["hierarchy"].items()
                  if "(osh4_history_v20)" in k}
        check(len(locators)==1,"recording owner missing")
        out.append(dict(clocks=clocks["expected_domains"],rom=test["rom_sha256"],
                        flashable=False,storage=list(locators.values())[0],
                        total=observed["resources"],timing=observed["timing"]["meets"],
                        budget=observed["budget"]))
    a,b=out
    check(a["clocks"]==b["clocks"] and a["rom"]==b["rom"],"clock or grid content changed")
    print("BASE",a)
    print("BANK",b)
    print("DELTA",{k:v-a["total"][k] for k,v in b["total"].items()})


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("before")
    p.add_argument("after")
    p.add_argument("--post",action="store_true")
    args=p.parse_args()
    if args.post:
        # Materializing the original sources prepends the legacy V9 tool
        # directory. Bind the HD CDC checker (including its own timing.py)
        # before that operation. It reads the actual synthesized netlist.
        import board_cdc
    first,second,info=same_inputs(args.before,args.after)
    print("PASS frozen input audit",info)
    if args.post:
        post(first,second)
