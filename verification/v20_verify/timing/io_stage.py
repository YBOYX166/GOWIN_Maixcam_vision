"""Opt-in PG200 fast RGB565 timing trial. No hardware access or image generation."""
from __future__ import annotations

from argparse import ArgumentParser
from contextlib import contextmanager
import json
from pathlib import Path
import re
import subprocess
import sys

HERE=Path(__file__).resolve().parent
sys.dont_write_bytecode=True
sys.path.insert(0,str(HERE.parent/"combo"))
import stage
import verify
import lab_timing
from stage import TOP,check,digest,put

OUT=stage.ROOT/".sim_out/v20/timing"
PADS="osh4_dvp_io_v20.v"
SAMPLER=stage.SRC/"timing"/PADS
PROFILE="rgb565_pads_rising_2"


def location(name):
    check(re.fullmatch(r"io_[a-z][a-z0-9_]{1,34}",name),"invalid lab project name")
    d=OUT/name
    check(d.resolve()==d and (d/"src").resolve()==d/"src","project alias")
    return d


def connect(original):
    """Replace consumers, leaving clocks, reset and package ports in place."""
    marker="    wire init_ok,phase_ok;"
    code=original.decode("ascii")
    check(code.count(marker)==1,"top integration marker")
    prefix,tail=code.split(marker)
    taps=[]
    for eye in (1,2):
        n=f"cam{eye}"
        for signal,count in (("data",1),("vsync",2),("href",2)):
            pin=n+"_"+signal
            check(prefix.count(pin)==1 and tail.count(pin)==count,"unexpected fanout "+pin)
            tail=tail.replace(pin,f"sample{eye}_{signal}")
            check(pin not in tail,"raw pin bypass "+pin)
        taps.append(f"""
    wire sample{eye}_vsync,sample{eye}_href;
    wire [7:0] sample{eye}_data;
    osh4_dvp_io_v20 camera{eye}_io(
        .pclk({n}_pclk),.pins({{{n}_vsync,{n}_href,{n}_data}}),
        .aligned({{sample{eye}_vsync,sample{eye}_href,sample{eye}_data}}));""")
    return (prefix+marker+"".join(taps)+tail).encode("ascii")


def recipe(dest,proof):
    # Derive everything from the immutable synthetic board, including the
    # memory model, calibration fixture, dual-pad SCCB and exact FDC bytes.
    parts,files,_,manifest=lab_timing.recipe(dest,2,2,proof)
    check(manifest["synthetic"] and not manifest["physical"] and
          not manifest["bitstream"] and "recorder" in manifest,"wrong parent profile")
    base=manifest["sources"]
    check(PADS not in files,"duplicate capture circuit")
    parts[PADS]=SAMPLER.read_bytes()
    original=stage.panel_sources(dual_only=True)[TOP+".v"]
    config=manifest["settings"]
    check(stage.apply_settings(original,config)==parts[TOP+".v"],"unexpected top")
    parts[TOP+".v"]=connect(original)
    del config["BUILD_ID"]
    seal=stage.stamp({**parts,"nodes.mem":files["nodes.mem"]},config,files["pg200.fdc"],2)
    config["BUILD_ID"]=int(seal[:8],16)
    parts[TOP+".v"]=stage.apply_settings(parts[TOP+".v"],config)
    files.update(parts)
    hdl={key:val for key,val in files.items() if key not in ("pg200.fdc","nodes.mem")}
    check(set(hdl)==set(base)|{PADS} and
          {key for key in base if digest(hdl[key])!=base[key]}=={TOP+".v"},
          "only pad capture and board wiring can differ")
    tcl=stage.project(dest,hdl,2)
    manifest.update(io_profile=PROFILE,recipe_sha256=seal,
                    tcl_hash=digest(tcl),sources={k:digest(v) for k,v in hdl.items()})
    return parts,files,tcl,manifest


@contextmanager
def local_build(directory):
    # The shared elaborator uses verify.run() and stage.IVL. Scope both
    # working directory and compiler temp files to the isolated new tree.
    original_dir,original_ivl=verify.OUT,stage.IVL
    verify.OUT=directory
    stage.IVL=dict(original_ivl,TEMP=str(directory),TMP=str(directory),TMPDIR=str(directory))
    try:
        yield
    finally:
        verify.OUT,stage.IVL=original_dir,original_ivl


def simulate(dest):
    exe=dest/"io.vvp"
    with local_build(dest):
        with (dest/"sim.log").open("xb") as log:
            kw=dict(cwd=dest,env=stage.IVL,stdout=log,stderr=subprocess.STDOUT,
                    check=True,timeout=60)
            subprocess.run([stage.OSS/"bin/iverilog.exe","-g2012","-s","tb_dvp_io","-o",exe,
                            *(dest/"src"/n for n in (PADS,"hd_dvp_rows_v20.v","hd_sensor_v20.v")),
                            HERE/"tb_dvp_io.sv"],**kw)
            subprocess.run([stage.OSS/"bin/vvp.exe",exe],**kw)
    return witness(dest)


def witness(dest):
    evidence=(dest/"sim.log").read_bytes()
    check(evidence.count(b"PASS DVP_IO pins=20 frames=8 columns=30720 rejects=8 reset_ticks=16")==1
          and evidence.count(b"edges=")==2 and b"FATAL" not in evidence,"DVP evidence")
    return {"log":digest(evidence),"bench":digest((HERE/"tb_dvp_io.sv").read_bytes())}


def build(name,proof):
    dest=location(name)
    check(not dest.exists(),"use a fresh project")
    parts,files,tcl,record=recipe(dest,proof)
    src=dest/"src"
    src.mkdir(parents=True)
    for key,data in files.items():
        check(Path(key).name==key,"source alias")
        put(src/key,data)
    record["pad_test"]=simulate(dest)
    with local_build(dest):
        record["compiled_primitives"]=stage.elaborate(dest,parts)
        record["test_frame"]=stage.check_header(dest,record["settings"])
    put(dest/"route.tcl",tcl)
    put(dest/"assembly.json",(json.dumps(record,indent=2)+"\n").encode("ascii"))


def inspect(name,lab=True):
    check(lab is True,"dedicated synthetic board only")
    dest=location(name)
    record=json.loads((dest/"assembly.json").read_bytes())
    _,files,tcl,expected=recipe(dest,record["recorder"]["name"])
    expected.update(pad_test=witness(dest),test_frame=digest((dest/"link.bin").read_bytes()),
        compiled_primitives={n:digest((stage.MODELS/n).read_bytes()) for n in
                             ("GTP_GPLL.v","GTP_INBUFDS.v","GTP_ODDR_E1.v")})
    check(record==expected and (dest/"route.tcl").read_bytes()==tcl,"manifest or Tcl drift")
    for n,data in files.items():
        path=dest/"src"/n
        check(path.resolve()==path and path.read_bytes()==data,"source drift "+n)
    return dest,record


def compare(name,prior):
    """Check that the previous independent clock/packet/depth recipe is exact."""
    da,a=lab_timing.inspect_lab(prior)
    db,b=inspect(name)
    omit={"tcl_hash","recipe_sha256","sources","settings","io_profile","pad_test"}
    clean=lambda rec:{k:v for k,v in rec.items() if k not in omit}
    config=lambda rec:{k:v for k,v in rec["settings"].items() if k!="BUILD_ID"}
    check(clean(a)==clean(b) and config(a)==config(b),"non-DVP change")
    top,rom=TOP+".v","osh4_grid_rom_v20.v"
    check(set(a["sources"])|{PADS}==set(b["sources"]) and
          {k for k,h in a["sources"].items() if h!=b["sources"][k]}=={top,rom},"HDL delta")
    check(stage.apply_settings(connect((da/"src"/top).read_bytes()),b["settings"])==
          (db/"src"/top).read_bytes(),"wiring differs")
    path=lambda x:(x/"src/nodes.mem").as_posix().encode()
    check((da/"src"/rom).read_bytes().replace(path(da),path(db))==
          (db/"src"/rom).read_bytes(),"grid reader differs")
    for k in ("nodes.mem","pg200.fdc"):
        check((da/"src"/k).read_bytes()==(db/"src"/k).read_bytes(),"unexpected "+k)
    print("A/B PASS",len(a["sources"])-2,"identical HDL, exact grid, headers, pins and clocks.")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("--packed-proof",help="create a new isolated project from a packed.py proof")
    p.add_argument("--compare",help="optional existing packed lab project to verify")
    a=p.parse_args()
    if a.packed_proof:
        build(a.name,a.packed_proof)
    d,r=inspect(a.name)
    if a.compare:
        compare(a.name,a.compare)
    print("PASS",r["io_profile"],len(r["sources"]),"sources. No board action or PDS run.")
