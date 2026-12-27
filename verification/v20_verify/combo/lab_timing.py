"""Synthetic, timing-only measurement path. Never construct a programming image.

This independent PDS workload has no optical meaning and no access to a
configured station. It hardcodes a TEST-NET endpoint and a diagnostic grid.
Neither the raw capture gate nor the physical commissioning gate accepts it.
"""
from __future__ import annotations

from argparse import ArgumentParser
import json
from pathlib import Path
import re
from zlib import crc32

import commission
import grid
import stage
from stage import TOP, OUT, check, digest, put

TYPE="lab_timing_only"


def location(name):
    check(re.fullmatch(r"lab_[a-z][a-z0-9_]{1,34}",name),"lab-only name required")
    dest=OUT/name
    check(dest.resolve()==dest and (dest/"src").resolve()==dest/"src","directory alias")
    return dest


def recipe(dest,mode,seed,packed_proof=None):
    check(type(mode) is int and mode in (2,3) and type(seed) is int and seed in (1,2,3),
          "timing modes: RGB565 fast or Y8 only")
    # Never import a physical link or host approval. Static ENABLE keeps
    # the datapath live through synthesis. A synthetic-only ID and endpoint
    # prevent accepting this workload as a registered metrology station.
    link=dict(MODE=mode,SWAP=0,SRC_IP=0xc0000201,DST_IP=0xc0000202,
              SRC_MAC=0x020000000001,DST_MAC=0x020000000002)
    hardware=commission.SYNTHETIC
    payload=grid.fixture()
    check(crc32(payload)==hardware["GRID_CRC"]==0x3fdd0e2f,"diagnostic pattern changed")
    image=grid.image(grid.stream(payload,1))
    config=commission.settings(link,hardware,1,False,0x7f200021,synthetic=True)
    config["ENABLE"]=1
    parts=commission.source_pack(False,mode)
    if packed_proof is not None:
        from packed import specialize,proven
        proof=proven(packed_proof)
        parts=specialize(parts)
    parts["osh4_grid_rom_v20.v"]=grid.source(dest/"src/nodes.mem")
    controller=stage.private_ip()
    fdc,pins=stage.constraints()
    check(not parts.keys()&controller.keys(),"name collision")
    seal=stage.stamp({**parts,"nodes.mem":image},config,fdc,seed)
    config["BUILD_ID"]=int(seal[:8],16)
    parts[TOP+".v"]=stage.apply_settings(parts[TOP+".v"],config)
    hdl={**parts,**controller}
    tcl=stage.project(dest,hdl,seed)
    outf={**hdl,"nodes.mem":image,"pg200.fdc":fdc}
    record=dict(top=TOP,target="PG2L200H-6 FBB676",profile=TYPE,synthetic=True,bitstream=False,
        commissioned=False,physical=False,seed=seed,dual_only=True,settings=config,
        sensor=stage.camera_profile(mode),recipe_sha256=seal,pins=pins,io_tables=True,
        controller_set=stage.IP_HASH,rom_hash=digest(image),tcl_hash=digest(tcl),
        fdc_hash=digest(fdc),sources={k:digest(v) for k,v in hdl.items()})
    if packed_proof is not None:
        record["recorder"]=proof
    return parts,outf,tcl,record


def stage_lab(name,mode,seed,packed_proof=None):
    dest=location(name)
    check(not dest.exists(),"new directory required")
    parts,files,tcl,manifest=recipe(dest,mode,seed,packed_proof)
    src=dest/"src"
    src.mkdir(parents=True)
    for key,data in files.items():
        check(Path(key).name==key,"source path")
        put(src/key,data)
    manifest["compiled_primitives"]=stage.elaborate(dest,parts)
    manifest["test_frame"]=stage.check_header(dest,manifest["settings"])
    put(dest/"route.tcl",tcl)
    put(dest/"assembly.json",(json.dumps(manifest,indent=2)+"\n").encode("ascii"))
    print("PASS lab timing-only staging",len(manifest["sources"]),"HDL sources. No bitstream.")


def inspect_lab(name):
    dest=location(name)
    src=dest/"src"
    record=json.loads((dest/"assembly.json").read_bytes())
    parts,files,tcl,expected=recipe(dest,record["settings"]["MODE"],record["seed"],
                                    record.get("recorder",{}).get("name"))
    expected["compiled_primitives"]={name:digest((stage.MODELS/name).read_bytes()) for name in
                                     ("GTP_GPLL.v","GTP_INBUFDS.v","GTP_ODDR_E1.v")}
    expected["test_frame"]=digest((dest/"link.bin").read_bytes())
    check(record==expected and (dest/"route.tcl").read_bytes()==tcl,"altered lab manifest")
    check(all((src/n).resolve()==src/n and (src/n).read_bytes()==v for n,v in files.items()),
          "altered lab sources")
    return dest,record


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("--mode",type=int,choices=(2,3),default=2)
    p.add_argument("--seed",type=int,choices=(1,2,3),default=2)
    p.add_argument("--packed-proof",help="verified result name produced by packed.py")
    args=p.parse_args()
    stage_lab(args.name,args.mode,args.seed,args.packed_proof)
    inspect_lab(args.name)
