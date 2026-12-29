"""Counterfactual plane disagreement only. Never change or publish a frame."""
from collections import Counter
import sys
from sparse import np,directory,budget,proof,LIVE,ORIGINAL,data,digest,export,require,document

METHODS=("native","plain","slopes","paired")


def run(label,seal):
    root=directory(label,create=False)
    doc=document(root/"index.json",seal)
    require(doc["synthetic"] and doc["offline_y8"] and not doc["authority"]
            and doc["input"]==LIVE and doc["source"]==proof() and len(doc["files"])==63,
            "unsealed")
    changes={}
    timing={}
    trace={}
    for k,(name,cohort,i,f,cam,x,y,probes,trusted,fields) in enumerate(data()):
        file=root/f"{k:02}.npy"
        require(file.resolve()==file and file.stat().st_size<400000 and
                doc["files"][k]==[name,i,len(x),digest(file)],"substituted_image")
        package=np.load(file,allow_pickle=False)
        require(package.shape==(len(x),6) and package.dtype==np.dtype("<i2")
                and np.array_equal(package[:,0],x) and np.array_equal(package[:,1],y),
                "wrong_geometry")
        _,_,plain,slopes,pair,tilt=package.T
        source=f["disp_q"]
        original={j:p(source,trusted) for j,p in probes.items()}
        for method,val in zip(METHODS,[source[y,x],plain,slopes,np.where(pair,slopes,-1)],strict=True):
            valid=(val>max(0,64*cam["d_cx"]))&(val<96*64)&(x-val/64.>=5)
            q=source.copy()
            q[y[valid],x[valid]]=val[valid]
            # Keep the native confidence and number of usable sites exactly.
            # Only an alternative code at an ALREADY valid sensor ray is tested.
            for branch,axis,u,v,native,expected in fields:
                fixed=native/64.-expected
                delta=q[v,u]/64.-expected
                old,now=np.abs(fixed)>.75,np.abs(delta)>.75
                label_id="/".join([cohort,branch,"top" if axis==0 else "walls",method])
                row=changes.setdefault(label_id,Counter())
                row.update(n=len(old),conflict=int(now.sum()),repaired=int((old&~now).sum()),
                           harmed=int((~old&now).sum()),altered=int((q[v,u]!=native).sum()),
                           absolute=float(np.abs(delta).sum()),gross=int((np.abs(delta)>3.).sum()))
            results={j:p(q,trusted) for j,p in probes.items()}
            for j,r in results.items():
                require([t["valid"] for t in r["faces"]]==
                        [t["valid"] for t in original[j]["faces"]],"coverage_changed")
            pair_ok=all(t["ok"] for t in results.values())
            row=timing.setdefault(cohort+"/"+method,Counter())
            before=all(t["ok"] for t in original.values())
            row.update(n=1,old=int(results["old"]["ok"]),full=int(results["full"]["ok"]),
                       both=int(pair_ok),gained=int(not before and pair_ok),
                       lost=int(before and not pair_ok))
            detail=trace.setdefault(name,{}).setdefault(method,[])
            detail.append([j+":"+str(t["face"]) for j,r in results.items()
                           for t in r["faces"] if t["conflict"]]+
                          [j+":inadequate" for j,r in results.items() if not r["ok"] and
                           not any(t["conflict"] for t in r["faces"])])
            require((not detail[-1])==pair_ok,"reason")
            del q
        del f,source,trusted
    prev=document(ORIGINAL,LIVE)
    for scope,val in prev["scopes"].items():
        group=scope.replace("_","/")+"/native"
        require(changes[group]["n"]==val["native"] and changes[group]["conflict"]==val["conflict"],
                "unmatched_samples")
    for group,row in changes.items():
        row["mae_proxy_px"]=round(row.pop("absolute")/row["n"],6) if row["n"] else None
    require(timing["same/native"]["both"]==33 and timing["same/native"]["n"]==45
            and timing["change/native"]["n"]==18 and len(trace)==21,"reference_counts")
    bundle={}
    for name,methods in trace.items():
        key=name.rsplit("/",1)[0]
        cohort=prev["visits"][name]["cohort"]
        for method,failed in methods.items():
            row=timing[cohort+"/"+method]
            row.update(visits=1,visits_ok=int(not any(failed)))
            bundle.setdefault((key,cohort,method),[]).extend(failed)
    for (_,cohort,method),all_errors in bundle.items():
        require(len(all_errors)==9,"missing_visit")
        timing[cohort+"/"+method].update(groups=1,groups_ok=int(not any(all_errors)))
    require(proof()==doc["source"],"source_changed")
    score=dict(input=seal,peak_mib=budget(),cases=trace,sensor=changes,counters=timing,
               synthetic=True,ground_truth=False,authority=False)
    print("SCORE",export(root/"score.json",score),score["peak_mib"])
    for name,row in timing.items():
        print(name,row["both"],row["visits_ok"],row["groups_ok"],row["gained"],row["lost"])


if __name__=="__main__":
    run(*sys.argv[1:])
