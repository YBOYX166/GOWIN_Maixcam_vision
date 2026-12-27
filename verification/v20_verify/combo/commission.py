"""Check a 720p calibration before staging a read-only candidate or a metric build.

The CLI elaborates synthetic examples only. No board, serial port, network
interface, photo, or raw capture is accessed. Physical staging requires a sealed
review, a previously verified link and, for metric, an independent approval.
"""
from __future__ import annotations

from argparse import ArgumentParser
from ipaddress import IPv4Address
import json
from pathlib import Path
import re
import sys
from zlib import crc32

from command import grid_reply
import grid
import stage
from stage import TOP, OUT, ROOT, check, digest, put
import chain

HOST = ROOT / "software/host_pc"
BUFFER = dict(BUF_ROWS=32, LOOKAHEAD_Y=12, LOOKBACK_Y=12)
METRIC = ("FX_INT", "FY_INT", "CX_INT", "CY_INT", "FB_MM_Q6", "GRID_CRC")
SYNTHETIC = dict(**BUFFER, FX_INT=1172, FY_INT=1172, CX_INT=640, CY_INT=360,
                 FB_MM_Q6=2250240, GRID_CRC=0x3fdd0e2f)


def source_pack(candidate, mode=0):
    parts = stage.panel_sources(dual_only=True,y8=mode==3)
    if candidate:
        extra = {p.name:p.read_bytes() for p in grid.GUARD}
    else:
        extra = chain.files("y8" if mode==3 else "fast32")
        fixture = extra.pop(chain.DUT+".v")
        check(b".IDLE_LIMIT(16384),.BUF_ROWS(32)" in fixture and
              (b".FMT(0)" if mode==3 else b".FMT(1)") in fixture,
              "core recipe changed")
        check(b".BUF_ROWS(32),.LOOKAHEAD_Y(12),.LOOKBACK_Y(12),.IDLE_LIMIT(16384)"
              in parts["osh4_pipeline_v20.v"], "depth cadence or remap bounds changed")
    for key, body in extra.items():
        check(key not in parts or body==parts[key], "mixed source versions "+key)
        parts[key]=body
    return parts


def checked_grid(payload, hw, epoch):
    sys.path.insert(0, str(HOST))
    from geometry_v11.v20.calibration import warp
    check(type(epoch) is int and 1<=epoch<=255,"epoch must fit one header byte")
    check(type(payload) is bytes and len(payload)==29808, "grid length")
    check(type(hw) is dict and set(hw)==set(BUFFER)|set(METRIC)
          and all(type(v) is int for v in hw.values()),"hardware keys or types")
    check(all(hw[k]==v for k,v in BUFFER.items()),"grid buffer limits")
    check(hw["GRID_CRC"]==crc32(payload) and hw["GRID_CRC"] not in (0,0x5a0a959d),
          "wrong or diagnostic grid")
    check(0 < hw["FX_INT"] == hw["FY_INT"] < 65536 and 0 < hw["FB_MM_Q6"] < (1<<31)
          and 0 <= hw["CX_INT"] < 1280 and 0 <= hw["CY_INT"] < 720,"camera constants")
    encoded=grid.stream(payload,epoch)
    check(encoded==b"".join(warp.datagrams(payload,epoch)), "grid encoding differs from host")
    return encoded


def settings(link, hw, epoch, candidate, cid, synthetic=False):
    check(link["MODE"] in (0,1,2,3) and link["SWAP"] in (0,1), "invalid HD sensor mode")
    check(type(cid) is int and 0<=cid<=0xffffffff and (cid==0)==candidate, "profile ID")
    check(candidate or (synthetic and cid==0x7f200021) or
          (not synthetic and cid!=0x06000001 and cid>>16!=0x7f20),"diagnostic metric ID")
    base={k:link[k] for k in ("SRC_IP","DST_IP","SRC_MAC","DST_MAC","MODE","SWAP")}
    base.update(ENABLE=int(not synthetic), ENABLE_HISTORY=int(not candidate),
                RAW_ONLY=0, CANDIDATE=int(candidate), GRID_ID=cid, EPOCH=epoch)
    base.update({k:hw[k] for k in METRIC})
    return base


def assemble(name, *, candidate, synthetic, config, encoded, approval, seed):
    check(re.fullmatch(r"[a-z][a-z0-9_-]{1,42}",name),"project name")
    check(seed in (1,2,3) and OUT.resolve()==OUT,"seed or destination")
    check(len(encoded)==30108 and bool(config["CANDIDATE"])==candidate and
          config["ENABLE"]==int(not synthetic), "wrong profile")
    dest=OUT/name
    src=dest/"src"
    check(dest.resolve()==dest and not dest.exists(),"new isolated directory required")
    parts=source_pack(candidate,config["MODE"])
    vendor=stage.private_ip()
    parts["osh4_grid_rom_v20.v"]=grid.source(src/"nodes.mem")
    check(not (vendor.keys() & parts.keys()),"source collision")
    fdc,pins=stage.constraints()
    encoded_image=grid.image(encoded)
    seal=stage.stamp({**parts,"nodes.mem":encoded_image},config,fdc,seed)
    config=dict(config,BUILD_ID=int(seal[:8],16))
    parts[TOP+".v"]=stage.apply_settings(parts[TOP+".v"],config)
    src.mkdir(parents=True)
    put(src/"nodes.mem",encoded_image)
    put(src/"pg200.fdc",fdc)
    for key,data in {**parts,**vendor}.items():
        check(key==Path(key).name, "unsafe filename")
        put(src/key,data)
    primitives=stage.elaborate(dest,parts)
    if not synthetic:
        tcl=stage.project(dest,{**parts,**vendor},seed)
        put(dest/"route.tcl",tcl)
    rec=dict(top=TOP,seed=seed,profile="candidate" if candidate else "metric",
             physical=False,synthetic=synthetic,recipe_sha256=seal,settings=config,
             pins=pins,compiled_primitives=primitives,controller_set=stage.IP_HASH,
             fdc_hash=digest(fdc),rom_hash=digest(encoded_image),
             tcl_hash=None if synthetic else digest(tcl),approval=approval,
             sources={n:digest(v) for n,v in {**parts,**vendor}.items()})
    put(dest/"assembly.json",(json.dumps(rec,indent=2)+"\n").encode("ascii"))
    return rec


def _physical(raw_stage, run, review_sha256):
    """No fallback to a VGA grid or to a test grid if the binding differs."""
    from route import inspect
    sys.path.insert(0,str(HOST))
    from geometry_v11.v20.calibration import review
    _, raw=inspect(raw_stage)
    link=raw["settings"]
    receipt=review.read(run)
    check(receipt.digest==review_sha256,"unverified review")
    metadata=json.loads(receipt.body)
    record=metadata["candidate"]
    check(record["schema"]==review.VERSION and record["run"]==run and
          record["simulated"] is False and record["registered"] is False and
          record["calib_id"]==0,"physical calibration required")
    check(record["peer"]==[str(IPv4Address(link["SRC_IP"])),52010] and
          record["swap"] is bool(link["SWAP"]) and record["raw_epoch"]==link.get("EPOCH",1)
          and record["sensor_mode"]==link["MODE"] and
          record["raw_recipe_sha256"]==raw["recipe_sha256"] and
          record["input_format"]==("Y8" if link["MODE"]==3 else "RGB565"),
          "camera build, format or peer mismatch")
    check(record["warp"]["grid_sha256"]==digest(receipt.grid) and
          record["warp"]["grid_crc32"]==crc32(receipt.grid),"mismatched review grid")
    return link,receipt,record,review


def candidate_build(name, *, raw_stage, run, review_sha256, epoch, seed=2):
    """Build a serial-only checker. The candidate cannot transmit pixels."""
    link,receipt,record,_=_physical(raw_stage,run,review_sha256)
    hw=record["hardware"]
    data=checked_grid(receipt.grid,hw,epoch)
    cfg=settings(link,hw,epoch,True,0)
    return assemble(name,candidate=True,synthetic=False,config=cfg,encoded=data,
                    approval=dict(review=receipt.digest), seed=seed)


def verify_candidate(name, *, link, hardware, epoch, review_sha256, encoded):
    """Bind the short hardware selector to the complete local candidate manifest."""
    check(re.fullmatch(r"[a-z][a-z0-9_-]{1,42}",name),"candidate stage name")
    root=OUT/name
    src=root/"src"
    check(root.resolve()==root and src.resolve()==src,"candidate directory")
    record=json.loads((root/"assembly.json").read_bytes())
    check(record["profile"]=="candidate" and not record["synthetic"] and
          record["approval"]=={"review":review_sha256} and record["seed"] in (1,2,3),
          "unrelated candidate")
    parts=source_pack(True,link["MODE"])
    parts["osh4_grid_rom_v20.v"]=grid.source(src/"nodes.mem")
    image=grid.image(encoded)
    fdc,pins=stage.constraints()
    config=settings(link,hardware,epoch,True,0)
    seal=stage.stamp({**parts,"nodes.mem":image},config,fdc,record["seed"])
    config["BUILD_ID"]=int(seal[:8],16)
    check(record["recipe_sha256"]==seal and record["settings"]==config and
          record["pins"]==pins and record["rom_hash"]==digest(image) and
          record["controller_set"]==stage.IP_HASH,"candidate receipt drift")
    parts[TOP+".v"]=stage.apply_settings(parts[TOP+".v"],config)
    parts.update(stage.private_ip())
    check(record["sources"]=={k:digest(v) for k,v in parts.items()},"manifest mismatch")
    parts.update({"nodes.mem":image,"pg200.fdc":fdc})
    check(all((src/k).resolve()==src/k and (src/k).read_bytes()==v for k,v in parts.items()),
          "candidate source drift")
    return seal


def metric_build(name, *, raw_stage, run, review_sha256, profile, candidate_name,
                 serial_receipt, seed=2):
    """A physical candidate ROM check alone must never authorize metric output."""
    link,receipt,record,review=_physical(raw_stage,run,review_sha256)
    hw=record["hardware"]
    data=checked_grid(receipt.grid,hw,profile.cfg_epoch)
    candidate_recipe=verify_candidate(candidate_name,link=link,hardware=hw,
                                      epoch=profile.cfg_epoch,review_sha256=review_sha256,
                                      encoded=data)
    reply=grid_reply(serial_receipt)
    check(re.fullmatch("[0-9a-f]{64}",candidate_recipe) and
          reply["build_id"]==int(candidate_recipe[:8],16) and reply["profile"]=="candidate"
          and reply["installed"] and not reply["fault"] and
          reply["sensor_mode"]==record["sensor_mode"] and
          reply["cfg_epoch"]==profile.cfg_epoch and reply["swap"] is profile.swap and
          (reply["source_ip"],reply["port"])==profile.peer, "candidate installation evidence")
    review.bind(profile,receipt,installed_crc32=reply["measured_crc32"])
    cfg=settings(link,hw,profile.cfg_epoch,False,profile.calib_id)
    return assemble(name,candidate=False,synthetic=False,config=cfg,encoded=data,
                    approval=dict(review=receipt.digest,candidate=candidate_recipe,
                                  serial=digest(serial_receipt)),seed=seed)


def smoke(name,mode=2):
    # This is a fabricated optical target. It cannot arm, has no route
    # script, and must never be associated with a user camera.
    link=dict(MODE=mode,SWAP=1,SRC_IP=0xc0000201,DST_IP=0xc0000202,
              SRC_MAC=0x020000000001,DST_MAC=0x020000000002)
    data=checked_grid(grid.fixture(),SYNTHETIC,1)
    for candidate,label in ((True,"candidate"),(False,"metric")):
        cfg=settings(link,SYNTHETIC,1,candidate,0 if candidate else 0x7f200021,True)
        info=assemble(name+"_"+label,candidate=candidate,synthetic=True,config=cfg,
                      encoded=data,approval=None,seed=2)
        print(f"PASS {label} disabled top, {len(info['sources'])} files, no PDS script")
    for action in (
        lambda: checked_grid(grid.fixture(),SYNTHETIC,256),
        lambda: checked_grid(grid.fixture(),dict(SYNTHETIC,BUF_ROWS=31),1),
        lambda: checked_grid(grid.fixture(),dict(SYNTHETIC,GRID_CRC=1),1),
        lambda: settings(link,SYNTHETIC,1,False,0x7f200021),
        lambda: settings(link,SYNTHETIC,1,False,0x06000001),
    ):
        try:
            action()
        except AssertionError:
            continue
        raise AssertionError("invalid commissioning input accepted")
    print("PASS five negative cases")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("name",help="unused test prefix under .sim_out/v20/combo")
    p.add_argument("--mode",type=int,choices=(0,1,2,3),default=2)
    args=p.parse_args()
    smoke(args.name,args.mode)
