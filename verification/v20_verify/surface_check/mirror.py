"""Isolated synthetic R2 inspection. Requires the first, unchanged LIVE audit seal.

After all decisions, the public optical fixture permits an offline diagnostic
of rectified brightness maps for its final exposures. These Y8 planes are
NOT in actual LIVE packets. No fitting or ground-truth scorer is invoked.
This program neither supplies an alternate Q6 nor creates an acceptance mask.
"""
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
from sealed import (HERE,SEAL,SUITES,add,bind,count,key,ledger,np,peak,regions,report,
                    require,sites,sources,wire,document,digest,isolated)
from reference import replay


def classify(values,flags,q,expected,sy,*,still):
    # Only this evaluator sees the expected projection. No model values are
    # inputs to the photometric functions in reference.py or to the RTL.
    mask=values["assessed"]
    eligible=values["active"]&values["possible"]&~values["ambiguous"]
    bad=abs(q/64.-expected)>.75
    risk=values["risk"]
    fitted=(flags&128)!=0
    imp=abs(values["d"]-expected)>1.25
    near_tie=(risk&1)!=0
    remote=(risk&2)!=0
    weak=(risk&4)!=0
    split=(risk&8)!=0
    msg=dict(n=len(q),mismatch=count(~values["possible"]),ambiguous=count(values["ambiguous"]),
             measured_conflict=count(bad),centre_outside_4_92=count(eligible & ~mask))
    if still:
        msg["raw_without_uniqueness_or_lrc"]=count((flags&12)!=12)
        msg["conflict_with_uniqueness_and_lrc"]=count(bad&((flags&12)==12))
        msg["sparse_5x5_conflict"]=count(bad&((flags&32)==0))
    # Pair every alert count with its disagreement count. The difference
    # is the collateral loss a future rejection policy would need to face.
    for label,event in dict(
        assessed=mask,refined=fitted,no_central_correlation=~values["tex"],
        neighbour_wins=values["tex"]&~values["peak"],
        flat_peak=values["tex"]&values["peak"]&~fitted,
        weak_horizontal=values["dx"]*2<values["dy"],
        remote_not_separated=near_tie,strong_remote=remote,
        poor_gradient=weak,opposed_rows=split,
        agrees_with_shear=split&(values["split_direction"]==np.sign(sy)),
        any_alert=risk!=0,refined_alert=fitted&(risk!=0),
        refined_ambiguous=fitted&near_tie,
        refined_clear=fitted&(risk==0),
        no_correlation_alert=~values["tex"]&(risk!=0),
        impossible=imp,impossible_alert=imp&(risk!=0),
        impossible_refined=imp&fitted,impossible_strong_remote=imp&remote).items():
        active=event&mask
        msg[label]=count(active)
        msg[label+"_bad"]=count(active&bad)
    require(msg["refined"]+msg["no_central_correlation"]+msg["neighbour_wins"]+
            msg["flat_peak"]==msg["assessed"],"branch accounting")
    require(msg["impossible"]==msg["impossible_bad"],"one half pixel bound")
    return msg


def inspect(frame,face,region,cam,signature,scope,index):
    x,y,q,flags,expected=sites(face,frame,cam)
    early=index<8
    if early:
        flags=np.asarray(frame["conf"][y,x])
    else:
        require(not ((flags & (255^wire.CONF_LIVE)).any()),"no hidden confidence")
        bind(signature,scope,face,index-8,x,y,q,flags)
    # This call gets *only* sensor-side information and test addresses.
    meta=replay(frame["left"],frame["right"],y,x,q,flags,still=early)
    return classify(meta,flags,q,expected,region["sy"],still=early)


def run(live_sha,record):
    receipt=HERE/"live.json"
    fixed=document(receipt,live_sha)
    source=sources()
    require(fixed["benchmark"]==SEAL and fixed["receipts"]==SUITES and
            fixed["sha256"]==source and fixed["measurement_release"] is False,
            "fit, code or sealed LIVE gate changed")
    groups={}
    roofs={}
    for name,cohort,frames,cam,model,_ in ledger():
        probes,meta=regions(model,cam)
        sha=sha256(name.encode("ascii"))
        nested={}
        for index,frame in enumerate(frames):
            era="still" if index<8 else "mirror"
            for branch,probe in probes.items():
                for f in probe.faces:
                    counts=inspect(frame,f,meta[f.axis],cam,sha,branch,index)
                    label=f"{cohort}_{era}_"+key(branch,f.axis)
                    add(groups,label,counts)
                    if f.axis==0 and era=="mirror":
                        useful=("n","assessed","assessed_bad","refined_bad",
                                "no_central_correlation_bad","neighbour_wins_bad","flat_peak_bad",
                                "impossible","strong_remote_bad","opposed_rows_bad",
                                "any_alert","any_alert_bad","refined_clear","refined_clear_bad")
                        add(nested,branch,{k:counts[k] for k in useful})
        require(fixed["visits"][name]["sparse_live_digest"]==sha.hexdigest(),
                "site order, frozen geometry, q or LIVE flags changed")
        roofs[name]=nested
        del frame,frames
        peak()
    require(len(roofs)==21 and source==sources() and live_sha==digest(receipt),"changed live audit")
    for label,detail in fixed["scopes"].items():
        counterpart=groups[label.replace("_","_mirror_",1)]
        require(detail["native"]==counterpart["n"] and
                detail["conflict"]==counterpart["measured_conflict"],"not the frozen sites")
    isolated()
    source["mirror.py"]=digest(Path(__file__).resolve())
    out=dict(benchmark=SEAL,live_sha256=live_sha,sha256=source,synthetic_only=True,
             extra_rectified_y8_not_available_in_live=True,measurement_release=False,
             cohorts=groups,roof_details=roofs,peak_mib=peak())
    report(out,"mirror.json",record)
    for k,v in groups.items():
        if k.startswith("same_mirror"):
            print(k,"all",v["n"],"mismatch",v["mismatch"],"ties",v["ambiguous"],
                  "checked",v["assessed"],"bad",v["assessed_bad"],
                  "flagged",v["any_alert"],v["any_alert_bad"])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("live_sha")
    parser.add_argument("--record",action="store_true")
    run(**vars(parser.parse_args()))
