"""Simulate disjoint subsequent LIVE textures for a three-turn link check."""
from argparse import ArgumentParser
from dataclasses import replace
import json
from pathlib import Path
from unittest.mock import patch

import compare
import drive as d
from drive import digest, require, write, sim
import numpy as np


def extra(k):
    item, mode, ink = list(d.capture_plan())[k]
    item = replace(item,seed=item.seed+80080)
    cam = sim.camera(mode)
    return d.optical.prepare(item,cam,ink,False),cam


def run(job, origin, ids):
    d.cv2.setNumThreads(1)
    src = compare.folder_name(origin)
    parent = json.loads((src/"trial.json").read_bytes())
    receipt = json.loads((src/"complete.json").read_bytes())
    exe = src/"optical.exe"
    code = digest(Path(__file__))
    require(parent["code"]==d.sources() and parent["binary"]==digest(exe)
            and receipt["start"]==digest(src/"trial.json") and all(k in parent["ids"] for k in ids)
            and len(ids)==len(set(ids))>0,"unverified_core")
    out = compare.folder_name(job)
    out.mkdir()
    h = write(out/"follow.json",dict(origin=origin, binary=digest(exe), ids=ids,
                                      parent=digest(src/"complete.json"), driver=code))
    tags = []
    for k in ids:
        previous, meta, tag = compare.read(origin,k)
        require(receipt["receipts"][parent["ids"].index(k)]==tag,"invalid_parent")
        del previous
        dst = out/f"view{k:02d}"
        # Change only the optical random seed, not geometry, matching or RTL.
        with patch.object(d,"generated",extra):
            checksum = d.one(k,dst,exe,parent["code"])
        require(meta["inputs"]!=digest(dst/"pair.bin") and meta["q6"]!=digest(dst/"q6.bin"),
                "repeated_exposure")
        tags.append(checksum)
    require(code==digest(Path(__file__)) and parent["binary"]==digest(exe),"build_change")
    print("FOLLOW",write(out/"complete.json",dict(start=h,receipts=tags)))


def read(job,k,origin):
    folder = compare.folder_name(job)
    log = json.loads((folder/"follow.json").read_bytes())
    seal = json.loads((folder/"complete.json").read_bytes())
    require(log["driver"]==digest(Path(__file__)) and log["origin"]==origin and k in log["ids"]
            and log["parent"]==digest(compare.folder_name(origin)/"complete.json")
            and log["binary"]==digest(compare.folder_name(origin)/"optical.exe")
            and seal["start"]==digest(folder/"follow.json"),"replay_session")
    src = folder/f"view{k:02d}"
    proof = json.loads((src/"receipt.json").read_bytes())
    require(seal["receipts"][log["ids"].index(k)]==digest(src/"receipt.json") and
            proof["index"]==k and proof["q6"]==digest(src/"q6.bin")
            and proof["inputs"]==digest(src/"pair.bin") and proof["events"]==digest(src/"sim.log"),
            "changed_corroboration")
    return tuple(np.frombuffer((src/"q6.bin").read_bytes(),sim.DTYPE).reshape(8,720,1280)),proof


if __name__=="__main__":
    ap=ArgumentParser()
    ap.add_argument("label")
    ap.add_argument("base")
    ap.add_argument("ids",type=int,nargs="+")
    a=ap.parse_args()
    run(a.label,a.base,a.ids)
