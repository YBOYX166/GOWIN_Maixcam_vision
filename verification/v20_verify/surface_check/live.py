"""Original held-out verdicts and geometric limits. Reads only Q6 + LIVE 0x92."""
import argparse
from collections import Counter
from hashlib import sha256
from sealed import (SEAL,SUITES,add,bind,count,key,ledger,np,peak,regions,report,
                    require,sites,sources,wire,window)


def geometry_only(face,field,cam,region,signature,scope,index):
    x,y,q,flags,pred=sites(face,field,cam)
    bind(signature,scope,face,index,x,y,q,flags)
    delta=q/64.-pred
    refined=(flags&128)!=0
    # For refined output the signed correction is in [-32,+32]. At exactly
    # half a pixel two centres are feasible. Count only unavoidable failures.
    d=(q.astype(np.int32)+32)//64
    tied=refined&(q%64==32)
    alt=d-tied
    distance=np.minimum(abs(d-pred),abs(alt-pred))
    impossible=distance>1.25
    left=window.within(region["left"],x,y,5.,5.)
    right=window.within(region["right"],x-d,y,6.,5.)
    other=window.within(region["right"],x-alt,y,6.,5.)
    both=left&right&other
    no_room=~(left&(right|other))
    bad=abs(delta)>.75
    require(not (impossible & ~bad).any(),"centre bound contradicted")
    return dict(samples=len(face.x),native=len(delta),conflict=count(bad),
                tied=count(tied),refined=count(refined),refined_conflict=count(refined&bad),
                fallback_conflict=count(~refined&bad),incompatible_centres=count(impossible),
                too_far=count(delta<-.75),too_near=count(delta>.75),
                beyond_3px=count(abs(delta)>3.),unavoidable_crossing=count(no_room),
                conflict_crossing=count(bad&no_room),conflict_left_crossing=count(bad&~left),
                conflicts_both_fit=count(bad&both),
                conflicts_fit_impossible=count(bad&both&impossible),both_fit=count(both))


def run(record):
    source=sources()
    visits={}
    totals={}
    states={}
    groups={}
    for name,cohort,frames,cam,model,prior in ledger():
        probes,meta=regions(model,cam)
        token=sha256(name.encode("ascii"))
        info=dict(cohort=cohort,old=[],full=[],top={})
        top=meta[0]
        info["top_shear_over_10px"]=round(10.*(abs(top["sx"])+abs(top["sy"])),5)
        numbers=states.setdefault(cohort,Counter())
        group=groups.setdefault(name.rsplit("/",1)[0],dict(old=True,full=True))
        for i,frame in enumerate(frames[8:]):
            q=frame["disp_q"]
            flags=frame["conf"]&wire.CONF_LIVE
            trusted=wire.reliable(q,flags)
            for branch,probe in probes.items():
                result=probe(q,trusted)
                require(result["reason"]==prior[i][branch],"prior verdict disagrees")
                if branch=="full":
                    failures=[s["face"] for s in result["faces"] if s["conflict"]]
                    require(failures==prior[i]["conflict"] and
                            result["supported"]==prior[i]["supported"],"changed face check")
                group[branch] &= result["ok"]
                numbers[branch+"_ok"]+=int(result["ok"])
                numbers[branch+"_frames"]+=1
                numbers[branch+"_top_veto"]+=int(any(
                    row["conflict"] and row["face"]==0 for row in result["faces"]))
                info[branch].append(result["reason"])
                for f in probe.faces:
                    data=geometry_only(f,frame,cam,meta[f.axis],token,branch,i)
                    add(totals,cohort+"_"+key(branch,f.axis),data)
                    if f.axis==0:
                        add(info["top"],branch,data)
            del q,flags,trusted
        info["sparse_live_digest"]=token.hexdigest()
        visits[name]=info
        del frames,frame
        peak()
    require(len(visits)==21 and source==sources(),"incomplete audit")
    require(states["same"]["old_frames"]==45 and states["same"]["full_frames"]==45
            and states["same"]["old_ok"]==34 and states["same"]["full_ok"]==41,
            "original published count")
    result=dict(benchmark=SEAL,receipts=SUITES,sha256=source,scopes=totals,
                statuses=states,groups=groups,visits=visits,peak_mib=peak(),
                synthetic_only=True,measurement_release=False)
    report(result,"live.json",record)
    print(states)
    for name,counts in totals.items():
        if name.startswith("same"):
            print(name,dict(counts))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--record",action="store_true")
    run(**vars(parser.parse_args()))
