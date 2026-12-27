"""Create an isolated PDS project. Never launches PDS or accesses hardware."""
from __future__ import annotations

import argparse
from hashlib import sha256
import ipaddress
import json
import os
from pathlib import Path
import re
import sys

from verify import ROOT, HERE, OUT, BOARD, SRC, PIPELINE, SOURCES, IVL, OSS, run, check

sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.parent / "core"))
from sensor import sensor_sources, profile

BASE = ROOT / "01_code"
DDR = BASE / "vsrc/ddr3_ip"
FDC = BASE / "pds/sCPU.fdc"
PINS = BASE / "pds/ddr3_pins.fdc"
IO = SRC.parent / "io_v8/io_v8.fdc"
PDS = Path(os.environ.get("PG200_PDS", "D:/PDS_2025.2/PDS_2025.2-ads"))
MODELS = (PDS.parent if PDS.name.lower() == "bin" else PDS)/"arch/vendor/pango/verilog/simulation"
TOP = "osh4_pg200_v20"
IP_HASH = "fc7c7852cc5ed8edcd10dba33fb3ee1d4212db0805fa5e0e27325ce5b5e95a39"
FDC_HASH = "ebcd3bc7812b0594a63599fbb560827fd3579671697727e6a5e3231c49c563ce"
PINS_HASH = "bc404ad0d885ff6f91aad07a6a9d5423a37e48675b43c3296283aa870c864694"
IO_HASH = "9591981bb9570b4b6b74813f0ed31bd3527466a4ff147d371fff83030a145aca"


def normalized(p):
    return p.read_bytes().replace(b"\r\n", b"\n")


def digest(data):
    return sha256(data).hexdigest()


def private_ip():
    paths = sorted([*DDR.glob("*.v"), *DDR.glob("*.vp")], key=lambda p: p.name.lower())
    check(len(paths) == 74 and all(p.resolve().parent == DDR for p in paths), "IP source set")
    key = digest(b"".join(p.name.lower().encode("ascii")+b"\0"+sha256(normalized(p)).digest() for p in paths))
    check(key == IP_HASH, "controller/PHY inputs changed")
    return {p.name:p.read_bytes() for p in paths}


def constraints():
    for path, checksum in [(FDC,FDC_HASH),(PINS,PINS_HASH),(IO,IO_HASH)]:
        check(digest(normalized(path)) == checksum, f"unexpected constraint revision {path}")
    io = normalized(IO).decode("utf-8-sig").splitlines()
    ddr = normalized(PINS).decode("utf-8-sig").splitlines()
    names = {"clk","rstn","uart_tx","uart_rx","rstn_out","mdio","mdc","txctl","txc"}
    for i in (1,2):
        names.update((f"i2c_scl[{i}]",f"i2c_sda[{i}]"))
        names.update(f"cam{i}_{suffix}" for suffix in ("pclk","vsync","href","reset"))
        names.update(f"cam{i}_data[{bit}]" for bit in range(8))
    names.update(f"txd[{bit}]" for bit in range(4))
    names.update(f"led[{bit}]" for bit in range(8))
    selected = [line for line in io if any("{p:"+n+"}" in line for n in names)]
    pins = re.findall(r"\{p:([^}]+)\} \{PAP_IO_LOC\} \{(\w+)\}", "\n".join(selected+ddr))
    loc = dict(pins)
    check(len(loc) == len(pins) == len(set(loc.values())) == 122 and names <= set(loc),
          "missing, duplicated, or aliased pin")
    check(loc["clk"] == "D18" and loc["ref_clk_p"] == "N3" and loc["txc"] == "G16",
          "wrong PG200 pin map")
    board = [
        "create_clock -name {clk_27m} [get_ports {clk}] -period {37.037}",
        "create_clock -name {cam1_pclk} [get_ports {cam1_pclk}] -period {10.416}",
        "create_clock -name {cam2_pclk} [get_ports {cam2_pclk}] -period {10.416}",
        "set_false_path -from [get_ports {rstn}]",
        "create_generated_clock -name {core54} -source [get_ports {clk}] -multiply_by 2 -divide_by 1 [get_pins {clocks/base_pll/CLKOUT1}]",
        "create_generated_clock -name {ref40} -source [get_ports {clk}] -multiply_by 40 -divide_by 27 [get_pins {clocks/base_pll/CLKOUT0}]",
        "create_generated_clock -name {mac125} -source [get_pins {clocks/base_pll/CLKOUT0}] -multiply_by 125 -divide_by 40 [get_pins {clocks/eth_pll/CLKOUT0}]",
    ]
    # Reuse only the DDR IP clock block. Keep its two bank relationships
    # intact. Never import legacy camera cuts or wildcard clk_27m paths.
    old = normalized(FDC).decode("utf-8-sig")
    lines = old[old.index("create_clock -name {ref_clk}"):old.index("# ---- clk_sys <-> DDR3")].splitlines()
    phy = [x for x in lines if x and not x.startswith("#")]
    check(sum(x.startswith("create_generated_clock") for x in phy)==6
          and not any("set_false_path" in x for x in phy)
          and sum("set_multicycle_path" in x for x in phy)==2, "unexpected PHY clocks")
    groups = ("clk_27m","core54","mac125","cam1_pclk","cam2_pclk","ddrphy_sysclk")
    cross = "set_clock_groups -asynchronous "+" ".join("-group [get_clocks {"+n+"}]" for n in groups)
    return ("\n".join(board+selected+ddr+phy+[cross])+"\n").encode("ascii"), loc


def previous_net(args):
    # Only reuse the direct-board unicast link tuple and eye order.
    # Never import a VGA camera model, grid ID, IP length, or checksum.
    name=args.from_mix
    check(re.fullmatch(r"mix42_[a-zA-Z0-9_]+",name),"MIX42 stage name")
    work=ROOT/".sim_out/v19"/name
    check(work.resolve()==work,"private source alias")
    hdl=json.loads((work/"assembly.json").read_bytes())["hdl"]
    def pinned(filename):
        f=work/"src"/filename
        check(f.resolve()==f and f.stat().st_size<1_000_000,"MIX42 file location")
        body=f.read_bytes()
        check(digest(body)==hdl[filename],"MIX42 source mismatch")
        return body
    found=re.findall(rb"\.PREFIX\(400'h([0-9a-fA-F]{100})\)",pinned("contest_path_v9.v"))
    order=re.findall(rb"\bV9_SWAP\s*=\s*([01])\b",pinned("depth_profile.vh"))
    check(len(found)==len(order)==1,"MIX42 tuple")
    prefix=bytes.fromhex(found[0].decode("ascii"))
    check(prefix[:8]==b"\x55"*7+b"\xd5" and prefix[20:23]==b"\x08\x00\x45"
          and prefix[31]==17 and prefix[42:46]==b"\xcb\x2a"*2,"MIX42 link type")
    check(sum(int.from_bytes(prefix[k:k+2],"big") for k in range(22,42,2))%65535==0,
          "legacy IPv4 checksum")
    args.dst_mac=prefix[8:14].hex()
    args.src_mac=prefix[14:20].hex()
    args.src_ip=str(ipaddress.IPv4Address(prefix[34:38]))
    args.dst_ip=str(ipaddress.IPv4Address(prefix[38:42]))
    args.swap=int(order[0])


def network(args):
    def mac(text):
        raw = bytes.fromhex(text.replace("-","").replace(":",""))
        check(len(raw) == 6 and any(raw) and not raw[0]&1, "unicast 48-bit MAC required")
        return int.from_bytes(raw,"big")
    source, target = mac(args.src_mac), mac(args.dst_mac)
    a,b = [ipaddress.IPv4Address(v) for v in (args.src_ip,args.dst_ip)]
    check(a!=b and source!=target, "identical link addresses")
    check(all(u.is_private and not u.is_loopback and not u.is_multicast and not u.is_unspecified
              and not u.is_reserved for u in (a,b)), "direct private Ethernet only")
    return dict(SRC_MAC=source, DST_MAC=target, SRC_IP=int(a), DST_IP=int(b))


def project(directory, files, seed, io_tables=True):
    source = directory/"src"
    add = "\n".join(f"add_design {{{(source/n).as_posix()}}}" for n in sorted(files))
    check("}" not in directory.as_posix() and "{" not in directory.as_posix(), "unsafe project path")
    return f"""set work [file dirname [info script]]
cd $work
create_project combo.pds -project_type rtl -force -syn_tool ads -in_process
set_arch -family Logos2 -device PG2L200H -speedgrade -6 -package FBB676
{add}
add_constraint {{{(source/'pg200.fdc').as_posix()}}}
compile -top_module {TOP}
synthesize -ads -fanout_guide 32
dev_map
place -gplace_seed {seed}
route
route_optimize
report_timing{' -report_io_datasheet' if io_tables else ''}
puts "OSH4 PG200 OFFLINE PNR FINISHED"
""".encode("utf-8")


def put(path,data):
    with path.open("xb") as handle:
        handle.write(data)


def stamp(inputs, settings, fdc, seed):
    # A side-band selector for an archived assembly, not the root of trust.
    # Keep the complete SHA256 manifest and physical review with the build.
    meta=dict(sources={k:digest(v) for k,v in inputs.items()},settings=settings,
              fdc=digest(fdc),controller=IP_HASH,seed=seed)
    seal=digest(json.dumps(meta,sort_keys=True,separators=(",",":")).encode("ascii"))
    check(int(seal[:8],16)!=0,"reserved build id")
    return seal


def apply_settings(top, settings):
    body = top.decode("ascii")
    header,tail = body.split("\n)(",1)
    for key,value in settings.items():
        check(type(value) is int and value>=0, "bad parameter "+key)
        literal = str(value)
        if key in ("SRC_MAC","DST_MAC"):
            literal = f"48'h{value:012x}"
        elif key in ("SRC_IP","DST_IP","GRID_ID","GRID_CRC","BUILD_ID"):
            literal = f"32'h{value:08x}"
        elif key in ("ENABLE","ENABLE_HISTORY","RAW_ONLY","SWAP","CANDIDATE"):
            literal = f"1'b{value}"
        header,count = re.subn(r"\b"+key+r"=[^,\s]+",key+"="+literal,header)
        check(count==1,"top parameter marker "+key)
    return (header+"\n)("+tail).encode("ascii")


def camera_profile(mode):
    if mode==3:
        from sensor_y8 import profile as y8_profile
        return y8_profile(3)
    return profile(mode)


def y8_input(source):
    marker=b"hd_ingress_v20 #(.FMT(1),.AW(3)"
    check(source.count(marker)==1,"DVP format marker")
    return source.replace(marker,b"hd_ingress_v20 #(.FMT(0),.AW(3)")


def panel_sources(dual_only=False,y8=False):
    if y8:
        from sensor_y8 import sensor_sources as y8_sources
        parts = y8_sources()
    else:
        parts = sensor_sources()
    if dual_only:
        from dual_pads import camera_buses,timeout_width
        parts["i2c_master.v"]=camera_buses(parts["i2c_master.v"])
        parts["hd_phase_v20.v"]=timeout_width(parts["hd_phase_v20.v"])
    for path in [*PIPELINE, *SOURCES, SRC.parent/"contest_v10/phy_v10.v",
                 *(BOARD/("osh4_"+n+"_v20.v") for n in ("clocks","reset","rgmii","pg200","grid_boot"))]:
        raw = path.read_bytes()
        if path.name in parts:
            check(parts[path.name]==raw, "collision "+path.name)
        parts[path.name] = raw
    if y8:
        name="osh4_pipeline_v20.v"
        parts[name]=y8_input(parts[name])
    return parts

def elaborate(dirpath,inputs):
    # Only local copies. The encrypted controller simulation is not
    # available here. Parse its exact parameterized port declaration.
    ip=dirpath/"src/ddr3_test.v"
    body=ip.read_bytes().split(b"//MR0_DDR3",1)[0].rstrip()
    check(body.endswith(b");"),"controller pin declaration")
    declaration=dirpath/"ddr_ports.v"
    put(declaration,body+b"\nendmodule\n")
    primitives=[MODELS/(name+".v") for name in ("GTP_GPLL","GTP_INBUFDS","GTP_ODDR_E1")]
    check(all(f.is_file() for f in primitives),"Pango simulation primitives")
    args=[OSS/"bin/iverilog.exe","-g2012","-tnull","-s",TOP,"-s","GRS_INST",
          HERE/"grs.sv", *primitives, declaration, *(dirpath/"src"/name for name in inputs)]
    run(args,IVL)
    return {p.name:digest(p.read_bytes()) for p in primitives}


def check_header(dest, settings):
    # Stage only. Private tuples and packet bytes never leave the ignored tree.
    import subprocess
    from zlib import crc32
    values = ("SRC_MAC","DST_MAC","SRC_IP","DST_IP")
    net = [settings[k].to_bytes(6 if n<2 else 4,"big") for n,k in enumerate(values)]
    header = "".join(f"localparam [{8*len(b)-1}:0] {k}={8*len(b)}'h{b.hex()};\n"
                     for k,b in zip(values,net))
    put(dest/"link.vh",header.encode("ascii"))
    image = dest/"link.vvp"
    with (dest/"link.log").open("xb") as log:
        kwargs=dict(cwd=dest,env=IVL,check=True,timeout=60,stdout=log,stderr=subprocess.STDOUT)
        subprocess.run([OSS/"bin/iverilog.exe","-g2012","-s","GRS_INST","-s","tb_link",
                        "-o",image,HERE/"grs.sv",MODELS/"GTP_ODDR_E1.v",
                        dest/"src/osh4_mac_v20.v",dest/"src/osh4_rgmii_v20.v",HERE/"tb_link.sv"],**kwargs)
        subprocess.run([OSS/"bin/vvp.exe",image],**kwargs)
    b=(dest/"link.bin").read_bytes()
    check(len(b)==1402 and b[:8]==b"\x55"*7+b"\xd5" and b[8:20]==net[1]+net[0] and
          b[20:32]==bytes.fromhex("080045000560000040004011") and
          b[34:42]==net[2]+net[3] and b[42:50]==bytes.fromhex("cb2acb2a054c0000"),
          "incorrect OSH4 envelope")
    check(sum(int.from_bytes(b[k:k+2],"big") for k in range(22,42,2))%65535==0 and
          crc32(b[50:-8])==int.from_bytes(b[-8:-4],"big") and
          crc32(b[8:-4])==int.from_bytes(b[-4:],"little"),"MAC or IP checksum")
    return digest(b)


def stage(args):
    if args.from_mix:
        previous_net(args)
    check(re.fullmatch(r"[a-z][a-z0-9_-]{1,42}",args.name),"invalid project name")
    check(OUT.resolve()==OUT,"alias")
    OUT.mkdir(exist_ok=True,parents=True)
    dest=OUT/args.name
    check(not dest.exists() and dest.resolve().parent==OUT, "a new project name is required")
    inputs=panel_sources(args.dual_only,args.mode==3)
    vendor=private_ip()
    fdc,pins=constraints()
    check(not (inputs.keys() & vendor.keys()), "controller name collision")
    settings=dict(ENABLE=1,ENABLE_HISTORY=1,RAW_ONLY=1,MODE=args.mode,SWAP=args.swap,**network(args))
    seal=stamp(inputs,settings,fdc,args.seed)
    settings["BUILD_ID"]=int(seal[:8],16)
    inputs[TOP+".v"]=apply_settings(inputs[TOP+".v"],settings)
    source=dest/"src"
    source.mkdir(parents=True)
    all_files={**inputs,**vendor}
    for name,data in all_files.items():
        check(Path(name).name==name,"invalid source")
        put(source/name,data)
    put(source/"pg200.fdc",fdc)
    result=elaborate(dest,inputs)
    wire=check_header(dest,settings)
    tcl=project(dest,all_files,args.seed)
    put(dest/"route.tcl",tcl)
    record=dict(top=TOP,target="PG2L200H-6 FBB676",profile="raw",stage_only=True,
                physical=False,seed=args.seed,settings=settings,sensor=camera_profile(args.mode),io_tables=True,
                dual_only=args.dual_only,
                pins=pins,compiled_primitives=result,controller_set=IP_HASH,recipe_sha256=seal,
                controller_gate="exact port declaration only, no encrypted simulation",
                fdc_hash=digest(fdc),tcl_hash=digest(tcl),test_frame=wire,
                sources={k:digest(v) for k,v in all_files.items()})
    put(dest/"assembly.json",(json.dumps(record,indent=2)+"\n").encode("utf-8"))
    print(f"PASS staged {len(inputs)} design sources, {len(vendor)} controller sources, "
          f"{len(pins)} unique package pins. PDS and devices untouched. {dest}")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("name",help="new subdirectory under .sim_out/v20/combo")
    p.add_argument("--seed",type=int,choices=(1,2,3),default=2)
    p.add_argument("--mode",type=int,choices=(0,1,2,3),default=0,
                   help="0-2 RGB565, 3 independent Y8 sensor and ingress experiment")
    p.add_argument("--dual-only",action="store_true",
                   help="specialize the unconnected SCCB bus 0 in staging, leaving buses 1+2 untouched")
    p.add_argument("--swap",type=int,choices=(0,1),default=0)
    p.add_argument("--from-mix",help="verified .sim_out/v19 MIX42 staging name, overrides link tuple and swap only")
    p.add_argument("--src-mac",default="02:00:00:00:00:01")
    p.add_argument("--dst-mac",default="02:00:00:00:00:02")
    p.add_argument("--src-ip",default="192.0.2.1")
    p.add_argument("--dst-ip",default="192.0.2.2")
    stage(p.parse_args())
