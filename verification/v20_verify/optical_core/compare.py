"""Matched-camera candidate predictions, before grading.

No scene metadata reaches solve(). One baseline run per unique optical
input, plus the continuous voter only where primary views were missing.
"""
import argparse
import json
from pathlib import Path
import re
import time

import drive as d
from drive import sim, cv2, np, digest, require, write, fingerprint
from hd_predict import source as original
from geometry_v11 import measure
from geometry_v11.v20 import hd, continuous
from udp_contest_v9 import reliable


def code():
    paths = [d.HERE/"compare.py", Path(d.__file__), Path(d.optical.__file__),
             Path(continuous.__file__)]
    return {**original(), **{f.relative_to(d.core.ROOT).as_posix():digest(f) for f in paths}}


def solve(frames, cam):
    h = fingerprint(frames)
    model,audit = hd.reconstruct(frames,cam)
    primary = dict(model=model, reason=audit["reason"], facets=audit["facets"], top=audit["top"],
                   source=audit["source"], ms=audit["elapsed_ms"])
    result = dict(pixel_sha256=h, cam=cam, primary=primary)
    shifts = []
    for k in (False,True):
        if not continuous.eligible(audit) or model is not None:
            row = primary
        else:
            t=time.perf_counter()
            try:
                extra, proof=continuous.rescue(frames,cam,boundary=k)
                n=proof["continuous"]
                row=dict(model=extra,reason="ok",vetoes=n["continuation_veto"],
                         voted=n["surviving"], flat_gain=n["flat_gain"])
            except measure.NUMERIC as exc:
                row=dict(model=None,reason=str(exc)[:96])
            row["ms"]=(time.perf_counter()-t)*1000.
            shifts.append(row["ms"])
        result["complete" if k else "angles"] = row
    require(h==fingerprint(frames),"modified exposure")
    result["new_work"]=bool(shifts)
    return result


def folder_name(name):
    require(re.fullmatch("[a-z][a-z0-9_]{0,23}",name), "fresh_trial_name")
    path = d.OUT/name
    require(path.resolve()==path,"redirected")
    return path


def read(job, key):
    root=folder_name(job)
    info=json.loads((root/"trial.json").read_bytes())
    require(info["code"]==d.sources() and info["binary"]==digest(root/"optical.exe")
            and key in info["ids"],"source changed")
    view=root/f"view{key:02d}"
    manifest=json.loads((view/"receipt.json").read_bytes())
    require(manifest["index"]==key and manifest["virtual_grid"] and not manifest["physical"]
            and manifest["synthetic_images"] and manifest["rtl"] and all(
                manifest[name]==digest(view/file) for name,file in (
                    ("inputs","pair.bin"),("q6","q6.bin"),("events","sim.log"))),
            "fixture mismatch")
    frames=tuple(np.frombuffer((view/"q6.bin").read_bytes(),sim.DTYPE).reshape(8,720,1280))
    return frames,manifest,digest(view/"receipt.json")


def analytic():
    for item in sim.matrix():
        for mode in ("hd_crop","hd_wide"):
            cam=sim.camera(mode)
            yield (tuple(sim.frames(item,cam)),cam)


def predict(name, trials):
    cv2.setNumThreads(1)
    destination=folder_name(name)
    destination.mkdir(parents=True)
    source=code()
    meta=dict(physical=False, blind=False, sensor_model="synthetic", code=source,
              kind="verilated" if trials else "analytic", opencv=cv2.__version__,numpy=np.__version__)
    rows=[]
    def save_row(data, stream):
        rows.append(data)
        print(json.dumps(data,sort_keys=True,allow_nan=False),file=stream,flush=True)
        if trials or len(rows)%8==0:
            print(len(rows),data["primary"]["reason"],"->",data["complete"]["reason"],flush=True)
    with (destination/"events.jsonl").open("x",encoding="ascii") as f:
        if not trials:
            for frames,cam in analytic():
                save_row(solve(frames,cam),f)
                del frames
        else:
            roster={}
            for job in trials:
                folder=folder_name(job)
                seal=json.loads((folder/"complete.json").read_bytes())
                require(seal["start"]==digest(folder/"trial.json"),"trial changed")
                items=json.loads((folder/"trial.json").read_bytes())["ids"]
                for k,chk in zip(items,seal["receipts"],strict=True):
                    require(k not in roster,"duplicate pose")
                    roster[k]=(job,chk)
            require(sorted(roster)==list(range(len(list(d.capture_plan())))),"incomplete trials")
            for k,(job,chk) in sorted(roster.items()):
                frames,m,h = read(job,k)
                noisy,cam = d.generated(k)
                require(chk==h and m["cam"]==cam and m["matched_reference"]==fingerprint(noisy)
                        and all(np.array_equal(a[col], b[col]) for a,b in zip(frames,noisy,strict=True)
                                for col in ("raw_left","raw_right")), "different input")
                result=solve(frames,cam)
                # Keep the same one-pixel remap border in the reference.
                twin=[]
                for a,b in zip(noisy,frames,strict=True):
                    layer=a.copy()
                    layer["left"]=b["left"]
                    layer["right"]=b["right"]
                    layer.flags.writeable=False
                    twin.append(layer)
                result.update(rtl_group=k,receipt=h,reference=solve(tuple(twin),cam))
                save_row(result,f)
                del frames,twin,noisy
    require(len(set(r["pixel_sha256"] for r in rows))==len(rows) and source==code(),
            "reused data or source drift")
    seal=write(destination/"predictions.json",dict(meta,rows=rows))
    print(name,seal,flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("trials",nargs="*")
    args=ap.parse_args()
    predict(args.name,args.trials)
