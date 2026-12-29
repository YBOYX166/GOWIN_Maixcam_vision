"""Is there observable evidence for ONE E97 disparity offset?

Only existing refine projections localize faces. No physical labels, reused
orthogonal normals, per-distance tuning or corrected sensor images. Operates
on the immutable development roster, one exposure group at a time.
"""
from collections import Counter
from pathlib import Path
import json
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"registration"))
import observations as obs
import predict as registry
sys.path.insert(0,str(HERE.parent/"face_consensus"))
import evaluate as previous
import psutil
import offset
from geometry_v11.joint import lines

PIN="ca8443bed5a12851c88e3d8dfde109c716ad68dd66334ec64c465d671d38d0a1"
tr, d=obs.tr,obs.d
np,cv2,need=d.np,d.cv2,d.require


def budget():
    info=psutil.Process().memory_info()
    peak=getattr(info,"peak_wset",info.rss)/1048576
    free=obs.memory()
    need(peak<205 and free>2.50,f"memory: peak {peak:.1f} MiB, free {free:.2f} GiB")
    return round(peak,2)


def sealed():
    path=previous.output("03")
    need(path.stat().st_size<2**20 and registry.sha(path)==PIN==path.with_suffix(".sha256").read_text().strip(),
         "different_prediction")
    body=json.loads(path.read_bytes())
    need(body["kind"]=="e97_faces" and body["development"] and body["authority"] is False
         and body["source"]==previous.version() and body["pairs"]==216 and len(body["rows"])==27,
         "not_e97")
    return body


def addresses(box,cam):
    """No disparity or reference truth in pixel selection."""
    hull=np.asarray(box["left"])
    facing=lines.facing(np.asarray(box["corners"]),cam)
    for axis,bit in enumerate(lines.BITS):
        if not facing[:,axis].any():
            continue
        start=bit if facing[1,axis] else 0
        i,j=lines.BITS[lines.BITS!=bit]
        quad=hull[start+np.array([0,i,i+j,j])]
        mask=np.zeros((480,640),np.uint8)
        cv2.fillConvexPoly(mask,np.rint(quad*32).astype(np.int32),1,shift=5)
        core=cv2.erode(mask,np.ones((13,13),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0)
        y,x=np.nonzero(core[::2,::2])
        yield axis,x*2,y*2
    # The area below the entire box, no floor supplied by the fitter.
    lo=max(7,int(hull[:,0].min())-128)
    hi=min(633,int(hull[:,0].max())+129)
    top=min(473,int(np.ceil(hull[:,1].max()))+7)
    y,x=np.mgrid[top:473:2,lo:hi:2]
    yield 3,x.ravel(),y.ravel()


def planes(box,cam,evidence,why,summary):
    fits={key:{} for key in offset.SPLITS}
    for axis,x,y in addresses(box,cam):
        # Same valid support in both halves. The two spatial folds contain
        # disjoint 14x14 tiles; adjacent windows may still overlap.
        value=evidence.med[:,y,x]
        good=(evidence.observed[1][y,x]&np.all(evidence.pairs[1:,y,x],axis=0)
              &np.all((value>0)&(value<6144),axis=0))
        parity=((x//14+y//14)%2)==1
        for key,field,valid in (("all",0,good),("first",1,good),("last",2,good),
                                ("even",0,good&~parity),("odd",0,good&parity)):
            try:
                fit=offset.plane(np.c_[x[valid],y[valid]],value[field,valid]/64.-cam["d_cx"],cam)
                if axis==3:
                    need(fit.coefficient[1]>.55*np.linalg.norm(fit.coefficient),"not_floor")
                fits[key][axis]=fit
                if key=="all":
                    summary.setdefault(("lid","wall","wall","floor")[axis],[]).append(fit)
            except (ValueError,np.linalg.LinAlgError) as exc:
                why[(key,"ground" if axis==3 else "object",str(exc)[:48])]+=1
    return {split:offset.equations(val) for split,val in fits.items()}


def run(code):
    need(len(code)==2 and code.isascii() and code.isdigit(),"run_id")
    out=d.ROOT/".sim_out"/"v20"/"right_angles"/("fit"+code+".json")
    need(out.resolve()==out and not out.exists() and not out.with_suffix(".sha256").exists(),
         "separate_run")
    budget()
    need(obs.ungraded() and obs.native.connect(),"dev_only")
    ref=sealed()
    parts=[Path(__file__).resolve(),Path(offset.__file__).resolve()]
    before={p.name:registry.sha(p) for p in parts}
    roster=ref["rows"]
    attempted=set()
    signed=[]
    counts=Counter()
    fits={}
    for key,frames,cam in obs.samples():
        budget()
        need(obs.ungraded() and cam==ref["camera"] and key in roster and key not in attempted,
             "camera_or_group")
        attempted.add(key)
        box=roster[key]["refine"]
        if "dims" in box:
            need(tr.shape(box,cam)==box,"changed_projection")
            ev=obs.native.Evidence(frames)
            signed.append(planes(box,cam,ev,counts,fits))
            del ev
        del frames
    need(obs.ungraded() and attempted==set(roster) and len(signed)==19,"group_count")
    result=offset.summarize(signed,ref["camera"])
    result["support"]={k:dict(planes=len(row),median_tiles=float(np.median([p.support for p in row])),
                                median_abs_px=round(float(np.median([p.residual for p in row])),5))
                       for k,row in fits.items()}
    result["misses"]={"/".join(k):v for k,v in counts.items()}
    need(before=={p.name:registry.sha(p) for p in parts} and ref==sealed(),"changed")
    result.update(source=before,development_only=True,samples=len(roster),anchors=len(signed),
                  pin=PIN,peak_mib=budget())
    out.parent.mkdir(parents=True,exist_ok=True)
    registry.write(out,result)
    print("peak_MiB",result["peak_mib"],result["support"])
    for key,group in result["groups"].items():
        if key.startswith("all/") or key.endswith("/any"):
            print(key,group["poses"],group["reason"],group.get("minimum_px"),group.get("improved"))
    print("audit_only",result["suggested_audit_px"],result["blocked"])


if __name__=="__main__":
    run(sys.argv[1])
