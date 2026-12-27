"""Read-only audit of precommitted public predictions and the three development streams."""
from collections import Counter
from hashlib import sha256
import json
import sys
from pathlib import Path
from reference import ROOT,HERE,EXTRA,ROM,ZNCC,require,np

sys.path[:0]=[str(HERE.parent/"shift_set"),str(HERE.parent/"material_set")]
import shift_reader
import material_reader
from shift_reader import wire,digest
from geometry_v11.v20 import hd_probe
from geometry_v11.v20.upright import window
from geometry_v11.joint import lines
import psutil

SUITES=dict(
    shift_walk="73ab71443440643fe181b8a982e03205b951cb5247ac7fce28cd087685a10025",
    material_mid="2dcd4dabc9f78191a848255eb506a2115505d587f59158707428a37219545194",
    material_ready="6495c31d150ed7c5f7d73fc1dac3a9038d131adcdfd67eb5e8069f0ddb819472",
)
SEAL="2477b134f6bdeb3565171852e7855e9a6d65ed6e8c7fac6f663ee23665a45bd7"
DIRECTORY=ROOT/".sim_out/v20/optical_warp/prediction_constrained01"
MANIFEST=DIRECTORY/"manifest.json"
# Public audit cohorts fixed by docs/V20_CONSTRAINED.md. No pixel or
# decision is omitted. This split is only used for aggregate reporting.
CHANGES={("material_mid",2),("material_ready",1)}


def peak():
    rss=psutil.Process().memory_info().peak_wset/1048576
    require(rss<210,"memory budget")
    return round(rss,3)


def sources():
    files=[ROM,ZNCC,EXTRA,HERE/"reference.py",HERE/"sealed.py",HERE/"live.py"]
    files.extend(Path(m.__file__).resolve() for m in
                 (shift_reader,material_reader,hd_probe,wire,window,lines))
    return {str(f.relative_to(ROOT).as_posix()):digest(f) for f in files}


def isolated():
    blocked={"grade","material_grade","shift_grade","recipe","radiance","shift_motion",
             "shift_stage","constrained","assess","predict"}
    require(not any(set(key.split("."))&blocked for key in sys.modules),"audit separation")


def document(path,token):
    require(path.resolve()==path and path.is_file() and path.stat().st_size<1024**2,
            "unexpected prediction artifact")
    raw=path.read_bytes()
    require(sha256(raw).hexdigest()==token,"prediction changed")
    return json.loads(raw)


def ledger():
    isolated()
    entry=document(MANIFEST,SEAL)
    require(entry["synthetic"] and not entry["physical"] and not entry["blind"] and
            entry["suites"]==SUITES,"not the public experiment")
    files=dict(entry["trials"])
    require(len(files)==len(entry["trials"])==7,"trial count")
    for suite,receipt in SUITES.items():
        n=1 if suite=="shift_walk" else 3
        reader=shift_reader if suite=="shift_walk" else material_reader
        taken=0
        for i,frames,cam,slot in reader.load(suite,receipt):
            j,k=divmod(i,4)
            require(i==taken and j<n,"wrong sequence")
            taken+=1
            name=f"{suite}_{j}.json"
            row=document(DIRECTORY/name,files[name])
            require(row["index"]==j and row["suite"]==suite and row["source"]==receipt
                    and row["slots"][i]==slot and row["cam"]==cam,"unbound observations")
            require(len(frames)==11 and all(not f.flags.writeable and f.dtype==wire.DTYPE
                    and f.shape==(720,1280) for f in frames),"source contract")
            if k!=3:
                frozen=row["frozen"].encode("utf8")
                require(sha256(frozen).hexdigest()==row["digest"],"fit changed")
                body=json.loads(frozen)
                require(body["cam"]==cam and body["diagnostic_only"],"unexpected camera")
                views=body["fits"]["linked"]["candidates"]
                checks=row["decision"]["detail"]["checks"]["linked"]
                require(len(views)==len(checks)==3,"missing fixed view")
                label="change" if (suite,j) in CHANGES else "same"
                yield f"{suite}/{j}/{k}",label,frames,cam,views[k],checks[k]["frames"]
            del frames
            peak()
        require(taken==4*n,"missing exposure")
    require(digest(MANIFEST)==SEAL,"changed experiment")
    isolated()


def regions(view,cam):
    """Project the already frozen cuboid only. No fitting and no alternative models."""
    old=hd_probe.prepare_q6(cam,view)
    full,_=window.support(view,cam)
    g=hd_probe.geometry(view,cam)
    corners=np.asarray(g["corners"])
    axes,_=lines.basis(corners)
    faces=lines.facing(corners,cam)
    metadata={}
    for a,bit in enumerate(lines.BITS):
        start=bit if faces[1,a] else 0
        n,m=lines.BITS[lines.BITS!=bit]
        idx=start+np.array([0,n,n+m,m])
        grad=cam["fx"]*cam["baseline_mm"]*axes[a]/(axes[a]@corners[start])
        metadata[a]=dict(left=np.asarray(g["left"])[idx],right=np.asarray(g["right"])[idx],
                         sx=float(grad[0]/cam["fx"]),sy=float(grad[1]/cam["fy"]))
    return dict(old=old,full=full),metadata


def sites(face,frame,cam):
    x,y=face.x,face.y
    q=np.asarray(frame["disp_q"][y,x])
    flags=np.asarray(frame["conf"][y,x]) & wire.CONF_LIVE
    ok=wire.reliable(q,flags)&(q>64.*cam["d_cx"])&(x-q/64.>=5.)
    x,y,q,flags=x[ok],y[ok],q[ok],flags[ok]
    expected=face.expected[ok]
    return x,y,q,flags,expected


def key(scope,axis):
    return scope+("_top" if axis==0 else "_walls")


def add(pool,name,data):
    pool.setdefault(name,Counter()).update(data)


def count(a):
    return int(np.count_nonzero(a))


def bind(sha,scope,face,index,x,y,q,flags):
    # Digest all actual addresses and masked LIVE observations, never the
    # EARLY full confidence byte or the extra diagnostic Y8 planes.
    sha.update(f"{scope}/{face.axis}/{index}/{len(q)}".encode("ascii")+b"\0")
    for a,fmt in ((x,"<u2"),(y,"<u2"),(q,"<u2"),(flags,"u1")):
        sha.update(np.ascontiguousarray(a,dtype=fmt))


def report(body,name,record):
    data=json.dumps(body,ensure_ascii=False,allow_nan=False,indent=2,sort_keys=True)+"\n"
    if record:
        path=HERE/name
        path.write_bytes(data.encode("utf8"))
        print(name,digest(path))
    print("peak",body["peak_mib"],"MiB")
