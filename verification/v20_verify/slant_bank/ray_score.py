"""Score-only comparison against the independently rendered box.

Read only already committed public synthetic schedules, after binding the
predictions to their own score. Nothing here can be imported by bank.py.
One measurement per unique native address, no repeated vote for overlap.
"""
from collections import Counter
from pathlib import Path
import json
import sys
import numpy as np


def first_surface(corners,cam,x,y):
    """Intersect each left ray with a box. Reject hidden or unshared faces."""
    edges=corners[[1,2,4]]-corners[0]
    lengths=np.linalg.norm(edges,axis=1)
    axes=edges/lengths[:,None]
    if np.min(lengths)<=0 or not np.allclose(axes@axes.T,np.eye(3),atol=1.e-6,rtol=0):
        raise ValueError("box_axes")
    ray=np.stack(((x-cam["cx"])/cam["fx"],(y-cam["cy"])/cam["fy"],np.ones(len(x))),1)
    # Orthogonal slab coordinates measured from vertex 0.
    left=-axes@corners[0]
    right=left+axes[:,0]*cam["baseline_mm"]
    slope=ray@axes.T
    moving=np.abs(slope)>1.e-12
    near=np.full_like(slope,-np.inf)
    far=np.full_like(slope,np.inf)
    np.divide(np.where(slope>0,-left,lengths-left),slope,out=near,where=moving)
    np.divide(np.where(slope>0,lengths-left,-left),slope,out=far,where=moving)
    face=near.argmax(axis=1)
    z=near.max(axis=1)
    low=(slope[np.arange(len(x)),face]>0)
    visible=np.where(low,right[face]<0,right[face]>lengths[face])
    common=((z>0)&(z<far.min(axis=1))&visible&
            np.all(moving|((left>=0)&(left<=lengths)),axis=1))
    expected=np.full(len(x),np.nan)
    expected[common]=cam["fx"]*cam["baseline_mm"]/z[common]+cam["d_cx"]
    return np.where(common,face,-1),expected


def run(label,seal,score):
    ref=Path(__file__).resolve().parent
    sys.path.insert(0,str(ref.parent/"constrained"))
    import assess
    from predict import SUITES,inputs,mobile,digest,io,require
    from sparse import directory,document,proof,LIVE,budget,export,SEAL
    budget()
    root=directory(label,create=False)
    doc=document(root/"index.json",seal)
    prev=document(root/"score.json",score)
    require(doc["source"]==proof() and doc["input"]==LIVE and prev["input"]==seal and
            not doc["authority"] and not prev["authority"] and len(doc["files"])==63,
            "prediction_origin")
    files=[root/f"{j:02}.npy" for j in range(63)]
    for file,record in zip(files,doc["files"],strict=True):
        require(file==file.resolve() and file.stat().st_size<400000 and digest(file)==record[-1],
                "changed_prediction")
    dest=mobile.dest("prediction_constrained01")
    orig_sha="6378ad0d2f7887b1cbede11c2209c95f4310f4d262f77049498aab0eea27eef2"
    require(digest(dest/"diagnostics.json")==orig_sha and digest(dest/"manifest.json")==SEAL,
            "wrong_render_set")
    old=io.read(dest/"diagnostics.json")
    require(old["input"]==SEAL and old["diagnostic_only"],"render_data")
    out={}
    j=0
    for suite in SUITES:
        labels=assess.schedule(suite)
        for index,frames,cam,receipt in inputs(suite):
            idx,stop=divmod(index,4)
            if stop==3:
                del frames
                continue
            same=old["results"][suite+"_"+str(idx)]["same"]
            box=labels["slots"][index]["object"]
            visit=f"{suite}/{idx}/{stop}"
            for t,frame in enumerate(frames[8:]):
                require(doc["files"][j][:2]==[visit,t],"visit_order")
                tab=np.load(files[j],allow_pickle=False)
                require(tab.ndim==2 and tab.shape[1]==6 and len(tab)==doc["files"][j][2],
                        "bad_shape")
                j+=1
                if not same:
                    continue
                x,y,flat,slopes,paired,tilt=tab.astype(np.int64).T
                require(np.all(np.diff(y*1280+x)>0),"duplicate_vote")
                native=frame["disp_q"][y,x]
                axis,truth=first_surface(np.asarray(box["corners"]),cam,x,y)
                a=out.setdefault("coverage",Counter())
                a.update(n=len(x),not_common=int((axis<0).sum()),visits=int(t==0),frames=1)
                for place,mask in (("roof",axis==0),("wall",axis>0)):
                    for mode,other in (("native",native),("plain",flat),("slopes",slopes),
                                       ("paired",np.where(paired,slopes,-1))):
                        ok=(other>max(0,cam["d_cx"]*64))&(other<96*64)&(x-other/64.>=5)
                        q=np.where(ok,other,native)
                        delta=np.abs(q[mask]/64.-truth[mask])
                        before=np.abs(native[mask]/64.-truth[mask])>.75
                        after=delta>.75
                        r=out.setdefault(place+"/"+mode,Counter())
                        r.update(n=len(delta),mae=float(delta.sum()),gross=int((delta>3.).sum()),
                                 conflict=int(after.sum()),repaired=int((before&~after).sum()),
                                 harmed=int((~before&after).sum()))
                del tab
            del frames,frame
            budget()
    require(j==63 and out["coverage"]["frames"]==45 and out["coverage"]["visits"]==15
            and proof()==doc["source"],"incomplete")
    for name,row in out.items():
        if name!="coverage":
            row["mae"]=round(row["mae"]/row["n"],6)
            print(name,row["n"],row["mae"],row["conflict"],row["gross"])
    body=dict(results=out,authority=False,synthetic=True,calibrated_ray_proxy=True,
              source=seal,score=score,algorithm=digest(Path(__file__).resolve()),peak=budget())
    print("RAYS",export(root/"rays.json",body),body["peak"],out["coverage"])


if __name__=="__main__":
    run(*sys.argv[1:])
