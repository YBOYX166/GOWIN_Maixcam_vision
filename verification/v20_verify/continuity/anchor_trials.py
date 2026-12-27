"""Factorial comparison on the same three development suites. No private inputs."""
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter
import json
from hashlib import sha256

from native_limits import (room, bindings, priors, PRIOR, SUITES, require, hd, io, inputs,
                           mobile, peak, isolated, work, wire, digest, ROOT, HERE)
from geometry_v11.v20.continuity import anchored, footprint
from geometry_v11.v20.continuity import borders

METHODS=("clipped_stereo","clipped_native","normalized_stereo","normalized_native")
ORDER=[(suite,k) for suite in SUITES for k in range(1 if suite=="shift_walk" else 3)]


def sources():
    code=bindings()
    for p in (Path(__file__),HERE/"anchor_score.py"):
        code[p.relative_to(ROOT).as_posix()]=digest(p)
    return code


def canonical(x):
    return json.dumps(x,allow_nan=False,sort_keys=True,separators=(",",":")).encode("utf8")


def checkpoint(folder,key,body=None):
    """Commit a completed quartet, never a partly evaluated stop.

    These local checksums detect source drift and incomplete copies. On
    resume the reader must still attest the original immutable exposures.
    """
    name=folder/("step_%02d.json"%key["step"])
    require(name.resolve()==name and name.parent==folder,"unsafe_checkpoint")
    if body is not None:
        require(not name.exists(),"no_overwrite")
        record=dict(key=key,data=body)
        sig=sha256(canonical(record)).hexdigest()
        with name.open("xb") as f:
            f.write(canonical(dict(payload=record,signature=sig)))
    if name.exists():
        data=io.read(name)
        record=data["payload"]
        require(record["key"]==key and sha256(canonical(record)).hexdigest()==data["signature"],
                "unusable_checkpoint")
        return record["data"]
    return None


def fit(key):
    room()
    dest=mobile.dest(key)
    require(not (dest/"anchor.json").exists() and not (dest/"scores.json").exists(),
            "choose_new_prediction")
    isolated()
    code=sources()
    prior=priors(code)
    dest.mkdir(exist_ok=True)
    require(all(p.is_file() and p.name in {f"step_{j:02d}.json" for j in range(len(ORDER))}
                for p in dest.iterdir()),"unsafe_resume")
    token_code=sha256(canonical(code)).hexdigest()
    trials=[]
    for suite in SUITES:
        labels=[]
        angles,eyes,live,ms=[],[],[],[]
        surfaces={"original":[], "normalized_native":[]}
        for seq,frames,c,token in inputs(suite):
            room()
            block,i=divmod(seq,4)
            tags,cam,seeds=prior[suite,block]
            require(seq==len(labels) and tags[seq]==token and token not in labels and c==cam,
                    "inputs")
            labels.append(token)
            if i==0:
                mark=dict(step=ORDER.index((suite,block)),suite=suite,index=block,code=token_code,
                          source=SUITES[suite],prior=PRIOR)
                cached=checkpoint(dest,mark)
            if cached is not None:
                if i==3:
                    trials.append(cached)
                    print("retained",suite,block)
                del frames
                continue
            t0=perf_counter()
            pair,row=anchored.inspect(frames[:8],cam,seeds[i] if i<3 else None)
            ms.append(1.e3*(perf_counter()-t0))
            require(tuple(row)==METHODS,"ablation_missing")
            if i<3:
                eyes.append(pair)
                angles.append(row)
                try:
                    original=borders.estimate(seeds[i],cam,pair) if seeds[i] is not None else None
                except borders.Unobservable:
                    original=None
                for tag,probe in (("original",original), ("normalized_native",row["normalized_native"][0])):
                    early=[(f["disp_q"],f["conf"]) for f in frames[:4]]
                    faces=footprint.inspect(probe,cam,early,live=False) if probe is not None else []
                    surfaces[tag].append((probe,faces))
                    del early
                live.append([(f["disp_q"].copy(),f["conf"]&wire.CONF_LIVE) for f in frames[8:]])
            else:
                require(all(test[1] is None for test in row.values()), "no_seed_control")
                detail={}
                for arm in METHODS:
                    entries=[r[arm] for r in angles]
                    check=anchored.consistency(entries,c,eyes,live)
                    values=[]
                    for (_,model,trace),tail in zip(entries,live,strict=True):
                        guard=work._one(model,c,work._fields(tail,3))
                        values.append(dict(model=model,recheck=guard,info=trace))
                    detail[arm]=dict(check=check,estimates=values)
                diagnostics={k:hd._plain(footprint.audit(v,c,eyes,live)) for k,v in surfaces.items()}
                for values in surfaces.values():
                    values.clear()
                item=dict(suite=suite,index=block,detail=hd._plain(detail),fit_all_ms=ms[:3],
                          coverage=diagnostics)
                require(sources()==code,"source_drift")
                trials.append(checkpoint(dest,mark,item))
                print(suite,block,[(sum(bool(v["model"]) for v in part["estimates"]),
                      part["check"]["reason"]) for part in detail.values()])
                angles,eyes,live,ms=[],[],[],[]
            del pair,row,frames
        require(not live and tags==labels,"incomplete_roll")
    isolated()
    room()
    require(sources()==code and [(t["suite"],t["index"]) for t in trials]==ORDER,"drift")
    doc=dict(synthetic=True,physical=False,metric_authorized=False,blind=False,
             trials=trials,methods=METHODS,prior=PRIOR,code=code)
    file=dest/"anchor.json"
    with file.open("xb") as f:
        f.write(canonical(doc))
    print("max_mib",peak())
    print("prediction",key,digest(file))


if __name__=="__main__":
    ap=ArgumentParser()
    ap.add_argument("name")
    fit(ap.parse_args().name)
