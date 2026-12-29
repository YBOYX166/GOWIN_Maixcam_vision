"""Two sequential E97 passes. Only compact geometry moves between poses.

Hold one immutable eight-frame window at a time. Checkpoints are bound to
algorithm, camera roll, graph and exposures. No scoring in this interpreter.
"""
from collections import Counter
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import json
import re
import sys
import psutil

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"triad"))
import triangulate as direct
from triangulate import samples,native,ungraded,tr,d,info,PREVIOUS,duel_mv,measure,sha
from observations import memory
from predict import write
from geometry_v11.v20 import face_information as fi

require,np=d.require,d.np
ARMS=("refine","closed",*fi.METHODS)


def room():
    mem=psutil.Process().memory_info()
    peak=getattr(mem,"peak_wset",mem.rss)/1048576
    require(memory()>2.5 and peak<215,"postpone_low_ram")
    return round(peak,2)


def bindings():
    paths=[Path(fi.__file__),HERE/"compare.py",HERE/"score_information.py"]
    return {**direct.version(),**{f.relative_to(d.ROOT).as_posix():sha(f) for f in paths}}


def canonical(data):
    return json.dumps(data,sort_keys=True,default=d.plain,allow_nan=False,separators=(",",":")).encode()


def runpath(code):
    require(re.fullmatch("[0-9]{2}",code),"run_index")
    folder=d.ROOT/".sim_out"/"v20"/"face_information"/code
    require(folder==folder.resolve(),"alias")
    return folder


def partition(folder,key,salt,stage,data=None):
    require(re.fullmatch("[0-9a-f]{64}",key) and stage in ("obs","pose"),"checkpoint_key")
    f=folder/(key+"_"+stage+".json")
    require(f.resolve()==f,"checkpoint_path")
    if data is not None:
        item=dict(exposure=key,token=salt,row=data,stage=stage)
        packet=dict(item=item,pin=sha256(canonical(item)).hexdigest())
        with f.open("xb") as out:
            out.write(canonical(packet))
    if not f.exists():
        return None
    require(f.stat().st_size<=131072,"checkpoint_size")
    pkt=json.loads(f.read_bytes())
    item=pkt["item"]
    require(item["exposure"]==key and item["stage"]==stage and item["token"]==salt and
            pkt["pin"]==sha256(canonical(item)).hexdigest(),"old_checkpoint")
    return item["row"]


def read_depth(frames,base,cam):
    ev=native.Evidence(frames)
    try:
        values=fi.observations(base,cam,*ev.observed)
        return dict(precision={k:v.p.tolist() for k,v in values.items()})
    except measure.NUMERIC as exc:
        return dict(reason=str(exc)[:80])


def collect(folder,salt,models,graph,camera):
    found={}
    resumed=0
    seen=set()
    for uid,frames,cam in samples():
        room()
        require(ungraded() and uid in models and uid not in seen and camera==cam,"wrong_input")
        seen.add(uid)
        if fi.triangles(uid,graph):
            data=partition(folder,uid,salt,"obs")
            if data is None:
                data=partition(folder,uid,salt,"obs",read_depth(frames,models[uid],cam))
            else:
                resumed+=1
            if "precision" in data:
                found[uid]={}
                for mode in fi.METHODS:
                    p=np.asarray(data["precision"][mode])
                    require(p.shape==(3,3) and np.isfinite(p).all() and
                            np.allclose(p,p.T) and np.linalg.eigvalsh(p).min()>0,"invalid_matrix")
                    found[uid][mode]=fi.leverage.Observation(np.asarray(models[uid]["dims"]),p)
        del frames
    require(seen==set(models),"missing_observation")
    print("panels",len(found),"recovered",resumed,"peak",room(),flush=True)
    return found


def challenge(uid,frames,models,graph,cam,stats):
    first=models[uid]
    cycles=len(fi.triangles(uid,graph))
    row=dict(refine=first,cycles=cycles,choice={},proposal_ms={})
    if not cycles:
        for name in ARMS[1:]:
            row[name],row["choice"][name]=first,"no_direct_cycle"
        return row
    _,current,frozen=tr.anchors(frames,dict(cam))
    require(current is not None and frozen==first,"anchor_changed")
    ev=native.Evidence(frames)
    checked={}
    for name in ARMS[1:]:
        start=perf_counter()
        try:
            if name=="closed":
                candidate,shift=direct.triad.propose(uid,graph,models,cam,name)
            else:
                candidate,shift=fi.propose(uid,graph,models,stats,cam,name)
            require(shift<=4.,"projection_guard")
            proposal=tr.shape(candidate,cam)
            key=sha256(canonical(proposal)).hexdigest()
            if key not in checked:
                checked[key]=duel_mv.validate(frames,current.chart,first,proposal,ev,
                                               current.proposal["method"])
            require(checked[key]==proposal,"wrong_proposal")
        except measure.NUMERIC as exc:
            row[name],row["choice"][name]=first,str(exc)[:80] or "numerical"
        else:
            row[name],row["choice"][name]=proposal,"used"
        row["proposal_ms"][name]=round((perf_counter()-start)*1000.,3)
    return row


def estimate(code):
    require(np.__version__=="2.0.2" and ungraded() and native.connect(),"prediction_env")
    room()
    folder=runpath(code)
    folder.mkdir(exist_ok=True,parents=True)
    dest=folder/"predictions.json"
    require(not dest.exists() and not dest.with_suffix(".sha256").exists(),"new_batch_required")
    source=bindings()
    salt=sha256(canonical([source,PREVIOUS,ARMS])).hexdigest()
    models,graph,camera=info.previous(*PREVIOUS)
    stats=collect(folder,salt,models,graph,camera)
    tally={}
    resumed=0
    for uid,frames,cam in samples():
        room()
        require(ungraded() and uid in models and cam==camera and uid not in tally,"mixed_roster")
        row=partition(folder,uid,salt,"pose")
        if row is None:
            row=partition(folder,uid,salt,"pose",challenge(uid,frames,models,graph,cam,stats))
        else:
            resumed+=1
        require(row["refine"]==models[uid],"reference_mismatch")
        tally[uid]=row
        del frames
    require(set(tally)==set(models) and bindings()==source and ungraded(),"drift")
    for name in ARMS[1:]:
        print(name,Counter(row["choice"][name] for row in tally.values()))
    print("recovered",resumed,"peak",room())
    write(dest,dict(source=source,pairs=216,rows=tally,salt=salt,methods=ARMS,prior=PREVIOUS,
                    scope="e97_dev",authority=False,operator_confirmed=False,blind=False,device=False))


if __name__=="__main__":
    estimate(sys.argv[1])
