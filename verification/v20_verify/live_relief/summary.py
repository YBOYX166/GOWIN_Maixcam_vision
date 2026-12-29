"""No labels are available until a complete prediction has been frozen."""
from argparse import ArgumentParser
from collections import Counter
import sys

from static_fit import HERE,budget,emit,json,need,np,path,sha256,versions

FIRST = "32edc8ec8cd0386f795af6096f7471ecf3adb0039b61836c448b430a5dae808f"


def split(name,rows):
    if name=="hd":
        ids={f"{s}/{k}" for s,n in (("shift_walk",4),("material_ready",12),("material_mid",12))
             for k in range(n)}
        need(set(rows)==ids,"order")
        return {k for k in ids if int(k.split("/")[-1])%4==3}
    sys.path.insert(0,str(HERE.parent/"registration"))
    from grade_views import verify, METHODS
    checked,_=verify("first01",FIRST)
    need(set(rows)==set(checked),"changed_e97")
    import grade
    return {r["source"] for r in grade.evaluate(checked,METHODS) if r["role"]=="empty"}


def grade_run(name,no,seal):
    source=path(name,no)
    body=source.read_bytes()
    need(sha256(body).hexdigest()==seal,"bad_digest")
    packet=json.loads(body)
    rows=packet["rows"]
    need(packet["suite"]==name and packet["versions"]==versions() and packet["development"]
         and not packet["authorized"] and not packet["physical"],"versions")
    empty=split(name,rows)
    need(len(empty)==(6 if name=="e97" else 7),"empty_roster")
    ok=[r for k,r in rows.items() if k not in empty and r["reason"]=="ok"]
    reject=Counter(r["reason"] for k,r in rows.items() if k not in empty and r["reason"]!="ok")
    result=dict(objects=len(rows)-len(empty),reject=dict(reject),returned=len(ok),
                empty=len(empty),false=sum(rows[k]["reason"]=="ok" or
                    rows[k].get("proposed",False) for k in empty),
                planes=dict(Counter(r["planes"] for r in ok)),
                complete=sum(r["exposures"]==r["supported"] for r in ok),
                ms=round(float(np.median([r["ms"] for r in rows.values()])),2))
    if ok:
        for field in ("median_px","mae_px","p90_px"):
            a=np.asarray([r[field] for r in ok])
            result[field]=dict(medians=np.median(a,axis=0).round(5).tolist(),
                               better_than_single=int((a[:,2]<a[:,0]).sum()),
                               better_than_temporal=int((a[:,2]<a[:,1]).sum()))
    print(json.dumps(result,allow_nan=False))
    need(versions()==packet["versions"] and sha256(source.read_bytes()).hexdigest()==seal,"change")
    emit(source.with_suffix(".score.json"),dict(suite=name,source=seal,summary=result,
                                                metric_authorized=False,results_verified=False))


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("suite",choices=("hd","e97"))
    parser.add_argument("run")
    parser.add_argument("seal")
    args=parser.parse_args()
    budget()
    grade_run(args.suite,args.run,args.seal)
