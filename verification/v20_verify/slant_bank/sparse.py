"""Source and prediction seals for the 63-frame, seven-trial Y8 diagnostic."""
from hashlib import sha256
from pathlib import Path
import re
import sys
import json

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"surface_check"))
from sealed import (np,psutil,ledger,regions,sites,bind,sources,document,wire,isolated,
                    peak,require,digest,ROOT,SEAL,SUITES)

LIVE="c60878d406b8f0a1014ed39234a6a1468412de8294a24d8318ecfee64342d34e"
ORIGINAL=HERE.parent/"surface_check"/"live.json"
CACHE=ROOT/".sim_out"/"v20"/"slant_bank"


def budget():
    require(psutil.virtual_memory().available>2450*1048576,"free_RAM")
    return peak()


def proof():
    files=["sparse.py","bank.py","predict_bank.py","score_bank.py"]
    return {**sources(),**{f:digest(HERE/f) for f in files}}


def directory(run,*,create):
    require(re.fullmatch("[0-9]{2}",run) is not None,"test_id")
    folder=CACHE/run
    require(folder==folder.resolve(),"cache_escape")
    if create:
        folder.mkdir(exist_ok=False,parents=True)
    require(folder.is_dir() and folder.resolve()==folder,"missing_trial")
    return folder


def data():
    budget()
    previous=document(ORIGINAL,LIVE)
    require(previous["benchmark"]==SEAL and previous["receipts"]==SUITES
            and previous["synthetic_only"] and not previous["measurement_release"]
            and previous["sha256"]==sources(),"lost_pin")
    count=0
    for name,cohort,frames,cam,model,prior in ledger():
        probes,_=regions(model,cam)
        sha=sha256(name.encode("ascii"))
        for i,f in enumerate(frames[8:]):
            budget()
            trusted=wire.reliable(f["disp_q"],f["conf"]&wire.CONF_LIVE)
            ids=[]
            groups=[]
            for branch,probe in probes.items():
                orig=probe(f["disp_q"],trusted)
                require(orig["reason"]==prior[i][branch],"original_verdict")
                for face in probe.faces:
                    u,v,q,flags,expected=sites(face,f,cam)
                    bind(sha,branch,face,i,u,v,q,flags)
                    ids.append(v.astype(np.int64)*1280+u)
                    groups.append((branch,face.axis,u,v,q,expected))
            addresses=np.unique(np.concatenate(ids))
            y,x=np.divmod(addresses,1280)
            require(len(y)<=25000,"bounded_batch")
            count+=1
            yield name,cohort,i,f,cam,x,y,probes,trusted,groups
            del trusted
        require(sha.hexdigest()==previous["visits"][name]["sparse_live_digest"],
                "changed_native_sites")
        del frames,f
        budget()
    require(count==63 and digest(ORIGINAL)==LIVE,"incomplete")
    isolated()


def export(path,payload):
    with path.open("xb") as target:
        target.write((json.dumps(payload,sort_keys=True,indent=2,allow_nan=False)+"\n").encode())
    return digest(path)
