"""Bind the OSR3 RTL witness, native queue and exact station worker.

A combined receipt is created offline only. It never opens a camera or
network port, and is deliberately separate from a physical wire proof.
"""
import argparse
import ctypes as ct
from hashlib import sha256
from pathlib import Path
import re

from dev_roll import OUT, require, save, read
from dev_pixels import sha
from geometry_v11.quality import cloud_input
from geometry_v11.v19 import osr3_live, osr3_input, ready3
import osr3_bridge
import ready3_test

NAME = r"osr3_host_\d{8}_\d{6}_\d{6}\.json"


def verify_delivery(rtl, reader):
    """Feed the full synthetic GMII transaction through the chosen native reader."""
    geom, grid, example = osr3_bridge.fixture()
    path = OUT/rtl["evidence"]/"gmii.bin"
    require(path.resolve(strict=True)==path, "indirect bridge path")
    blob = path.read_bytes()
    size = osr3_bridge.tx.GMII
    require(sha256(blob).hexdigest()==rtl["gmii_sha"] and
            len(blob)==1098*size, "GMII transaction changed")
    packet = [blob[i+50:i+size-4] for i in range(0,len(blob),size)]
    rx = osr3_live.publisher(geom.wire,grid,sha256(grid).hexdigest(),"iocp")
    require(Path(rx.lib._name)==ready3.DLL and rx.mode=="iocp", "unexpected queue")
    rx.delivery = cloud_input.Delivery((ct.c_uint8*cloud_input.LENGTH)(),osr3_bridge.ref.Local())
    for start,end in ((0,3),(3,1070),(1070,1071),(1071,1098)):
        osr3_bridge.ref.submit(rx,packet[start:end],2.+start*.000022,step=149)
        require(rx.dec.validated==int(end>=1070),"premature, missing or duplicated delivery")
        if end==1070:
            f=rx.ring[-1]
            require(f["raw"]==example.raw and f["frame_id"]==example.seq
                    and f["crc32"]==rtl["crc32"] and f["xyz8"]==example.xyz,
                    "stale image, point set, or CRC")
    require(rx.delivery.total==1 and rx.delivery.relay_loss==0 and
            reader==osr3_live.versions("iocp","OSR3"),"unverified relay")
    return dict(mac=1098, full=1, partial=3, hardware=False)


def collect(bridge, ready, digest, replay=True):
    require(re.fullmatch(r"osr3_bridge_\d{8}_\d{6}_\d{6}\.json",bridge)
            and re.fullmatch(r"[0-9a-f]{64}",digest),"receipt names")
    rtl=osr3_bridge.inspect(bridge) if replay else read(bridge)
    activation=ready3_test.readback(ready,digest)
    reader=osr3_live.versions("iocp","OSR3")
    require(activation["loopback"] is True and activation["adapter"]==ready3.versions()
            and activation["native"]==reader["native"]
            and rtl["native"]==osr3_input.versions("iocp")
            and rtl["native"]["native"]==reader["rollback_native"]
            and reader["worker"]==sha(Path(osr3_live.__file__)), "incompatible queue versions")
    result=dict(program=sha(Path(__file__)),bridge=bridge,bridge_sha=sha(OUT/bridge),
                readiness=ready,ready_sha=digest,receiver=reader,physical=False,
                images=False,synthetic=True)
    if replay:
        result["delivery"]=verify_delivery(rtl,reader)
    return result,rtl


def inspect(name, *, replay):
    require(re.fullmatch(NAME,name),"OSR3 host receipt name")
    recorded=read(name)
    result,rtl=collect(recorded["bridge"],recorded["readiness"],recorded["ready_sha"],replay)
    require(recorded.get("delivery")==dict(mac=1098,full=1,partial=3,hardware=False),
            "missing bridge transaction")
    if not replay:
        result["delivery"]=recorded["delivery"]
    require(result==recorded,"host evidence changed")
    return rtl,result["receiver"]


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument("--seal",nargs=3,metavar=("RTL","READY","READY_SHA256"))
    group.add_argument("--verify",metavar="HOST")
    args=p.parse_args()
    if args.verify:
        inspect(args.verify,replay=True)
        print("PASS bridge, native queue, and verified station worker")
    else:
        result,_=collect(*args.seal)
        save("osr3_host",result)
