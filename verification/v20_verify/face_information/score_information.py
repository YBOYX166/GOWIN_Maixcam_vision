"""Grade locked E97 predictions separately. Report aggregate statistics only."""
from pathlib import Path
import sys
import json
from collections import Counter
from hashlib import sha256
from compare import (ARMS,PREVIOUS,runpath,room,sha,np,d,write,fi,bindings,info,tr,
                     canonical,ungraded,require,partition)


def verify(code,seal):
    room()
    require(sys.flags.no_user_site and np.__version__=="1.26.4" and ungraded(),"scoring_env")
    folder=runpath(code)
    source=folder/"predictions.json"
    sig=source.with_suffix(".sha256")
    require(source.resolve()==source and sig.resolve()==sig and
            sha(source)==seal==sig.read_text().strip(),"not_frozen")
    data=json.loads(source.read_bytes())
    salt=sha256(canonical([bindings(),PREVIOUS,ARMS])).hexdigest()
    require(data["scope"]=="e97_dev" and data["source"]==bindings() and data["salt"]==salt
            and data["pairs"]==216 and data["prior"]==list(PREVIOUS)
            and data["methods"]==list(ARMS) and all(data[k] is False for k in
            ["device","operator_confirmed","authority","blind"]),"experiment_scope")
    models,graph,cam=info.previous(*PREVIOUS)
    rows=data["rows"]
    require({k:r["refine"] for k,r in rows.items()}==models,"baseline_drift")
    for k,r in rows.items():
        cycles=fi.triangles(k,graph)
        require(r["cycles"]==len(cycles) and r==partition(folder,k,salt,"pose"),"tamper")
        for m in ARMS[1:]:
            require(tr.shape(r[m],cam)==r[m],"not_physical")
            if r["choice"][m]=="used":
                require(cycles and "dims" in r[m],"no_cycle")
                if m!="closed":
                    for member in {k}|{key for pair in cycles for key in pair}:
                        require(m in partition(folder,member,salt,"obs")["precision"],
                                "incomplete_transfer")
            else:
                require(r[m]==r["refine"],"bad_fallback")
    require(sha(source)==seal and ungraded(),"changed_before_grading")
    return rows


def grade_batch(code,seal):
    rows=verify(code,seal)
    import grade
    require(Path(grade.__file__).resolve()==d.DRIVER/"grade.py","wrong_scorer")
    results=grade.evaluate(rows,ARMS)
    from field_lab_score import LIMITS
    poses=[r for r in results if r["role"]!="empty"]
    measured=[r for r in poses if r["role"]=="measured"]
    require((len(poses),len(measured),len(results))==(21,10,27),"bad_denominators")

    def flags(m):
        sides=[bool(r[m]["pass_sides"]) for r in poses]
        joint=[ok and r[m]["rel_pct"][3]<LIMITS[r["tier"]]
               for r,ok in zip(poses,sides,strict=True)]
        return dict(sides=sides,tight=[bool(r[m]["tight"]) for r in poses],
                    four=joint,five=[bool(r[m]["pass_all"]) for r in measured])

    def change(before,after):
        return [int((np.logical_not(before)&after).sum()),int((before&np.logical_not(after)).sum())]
    output={}
    for method in ARMS:
        hits=flags(method)
        errors=np.asarray([r[method]["rel_pct"][:4] for r in poses if "estimate" in r[method]])
        volume=errors[:,3]
        out=dict(counts={k:int(sum(v)) for k,v in hits.items()},returned=len(errors),
                 false_empty=sum(bool(r[method]["false"]) for r in results if r["role"]=="empty"),
                 worst_edge_pct=np.percentile(errors[:,:3].max(axis=1),[50,90]).round(5).tolist(),
                 volume_pct=np.percentile(volume,[50,90]).round(5).tolist(),
                 sides_pct=np.median(errors[:,:3],axis=0).round(5).tolist())
        if method!="refine":
            out["choices"]=dict(Counter(r["choice"][method] for r in rows.values()))
        for before in ("refine","closed"):
            base=flags(before)
            out["vs_"+before]={k:change(base[k],hits[k]) for k in hits}
        output[method]=out
        print(method,out["counts"],"new/lost",out["vs_refine"]["sides"],out["worst_edge_pct"])
    require(output["refine"]["counts"]==dict(sides=9,tight=2,four=4,five=2)
            and output["closed"]["counts"]==dict(sides=10,tight=5,four=6,five=2),"anchor_score")
    write(runpath(code)/"summary.json",dict(input=seal,methods=output,development=True,peak=room(),
                                            authority=False))


if __name__=="__main__":
    grade_batch(*sys.argv[1:])
