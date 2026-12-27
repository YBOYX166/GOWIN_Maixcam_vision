"""Owner-only 605-exposure builder. Workers never share a Verilator cwd."""
from argparse import ArgumentParser
from contextlib import contextmanager
import os
from pathlib import Path
import re
import shutil
from time import perf_counter
from uuid import uuid4

import movie_reader as public
from movie_reader import (io, path, stamp, digest, text, read, require, N, IDS, KIND, SHARDS)
from movie_motion import build, check, commitments, fresh, pictures
from render import eyes
from target import room

RAW = ("packets.bin","pairs.bin","data.json")


@contextmanager
def lock(folder,label):
    """An OS byte lock releases on worker death. Incomplete files remain private."""
    file=path(folder,f".{label}.lock")
    with file.open("a+b") as f:
        if f.tell()==0:
            f.write(b"\0")
            f.flush()
        f.seek(0)
        try:
            if os.name=="nt":
                import msvcrt
                msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("busy_"+label) from exc
        try:
            yield
        finally:
            f.seek(0)
            if os.name=="nt":
                msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
            else:
                fcntl.flock(f.fileno(),fcntl.LOCK_UN)


def move(source, target, owner):
    """Only our own vacant, same-root paths may be published. Never replace."""
    require(owner.is_absolute() and owner==owner.resolve() and
            all(p.parent==owner and p.resolve()==p for p in (source,target))
            and not target.exists(),"not_a_fresh_destination")
    source.rename(target)


def publish(folder,name,body):
    dst=path(folder,name)
    encoded=text(body).encode("utf-8")
    if not dst.exists():
        tmp=path(folder,f".tmp_{uuid4().hex}")
        with tmp.open("xb") as f:
            f.write(encoded)
            f.flush()
            os.fsync(f.fileno())
        move(tmp,dst,folder)
    require(dst.read_bytes()==encoded,"refuse_receipt_overwrite")
    return digest(dst)


def split(num,index,slots=()):
    require(type(num) is int and type(index) is int and 1<=num<=3 and 0<=index<num,
            "use --num 1..3 --index 0..num-1")
    requested=tuple(slots) or IDS
    require(len(set(requested))==len(requested)
            and all(type(i) is int and i in IDS for i in requested),"invalid_indices")
    return tuple(i for i in sorted(requested) if i%num==index)


def init(suite):
    target=public.root(suite)
    require(not target.exists(), "new_movie_required")
    driver,ref,sources=io.fixture()
    require(shutil.disk_usage(target.parent).free > 3*1024**3+
            sum(public.MATERIALIZED)*len(IDS)+32*1024**2, "movie_disk")
    plan=fresh(ref)
    staging=path(target.parent,f".new_{suite}_{uuid4().hex}")
    staging.mkdir()
    private=path(staging,"truth")
    private.mkdir()
    commitment=publish(private,"sealed.json",
                        dict(kind=KIND,seed=plan["seed"],motion_sha=stamp(plan)))
    io.core.write(path(staging,"packets.bin"),(driver/"packets.bin").read_bytes())
    record=dict(suite=suite,instrument=public.instrument(driver,ref,sources),
                commitments=commitments(plan),schedule_commit=commitment)
    initial=publish(staging,"start.json",record)
    with lock(target.parent,suite):
        move(staging,target,target.parent)
    require(public.validate(suite)[-1]==record, "changed_while_initializing")
    print("INITIAL",suite,initial,flush=True)
    return initial


def _load(suite, initial=None):
    folder,driver,ref,start=public.validate(suite)
    key=digest(path(folder,"start.json"))
    require((initial is None or key==initial) and stamp(start)==key,"wrong_initial")
    return folder,driver,ref,start,key


def _private(folder,ref,start):
    hidden=path(path(folder,"truth"),"sealed.json")
    require(digest(hidden)==start["schedule_commit"],"wrong_schedule_commit")
    private=read(hidden)
    plan=build(private["seed"],eyes(ref,"fitted"))
    require(private["kind"]==KIND and stamp(plan)==private["motion_sha"] and
            commitments(plan)==start["commitments"],"optical_commitment_changed")
    check(plan,ref)
    return plan


def private_plan(suite,seal):
    """Owner's post-prediction scoring only. Full publication seal required."""
    folder,ref,start,_,_=public.receipt(suite,seal)
    return _private(folder,ref,start)


def _write_raw(folder,item,slot,ref,start,plan,initial,*,verify=False):
    hashes=[]
    body=path(item,"pairs.bin")
    if verify:
        committed=public.raw_check(folder,item,slot,start)
    else:
        item.mkdir()
        io.core.write(path(item,"packets.bin"),path(folder,"packets.bin").read_bytes())
    with body.open("rb" if verify else "xb") as out:
        for frame in pictures(plan,ref,slot):
            hashes.append(io.native_hashes(frame))
            if verify:
                require(out.read(frame.nbytes)==frame.tobytes(),"ray_origin_mismatch")
            else:
                out.write(frame)
        if not verify:
            out.flush()
            os.fsync(out.fileno())
    require(len(hashes)==N and digest(path(folder,"start.json"))==initial
            and digest(path(path(folder,"truth"),"sealed.json"))==start["schedule_commit"],
            "input_changed_during_render")
    if not verify:
        publish(item,"data.json",dict(initial=initial,index=slot,binary=digest(body),eyes=hashes,
                commitments=public._marks(start,slot),frames=list(range(slot*N,(slot+1)*N))))
        committed=public.raw_check(folder,item,slot,start)
    require(committed["eyes"]==hashes,"wrong_native_exposure")


def _recover(folder,item,slot,start):
    """Move an incomplete local attempt aside, keeping verified immutable Y8.

    If an orphan trial.exe still owns the directory, an OS sharing failure
    is deliberately fatal. Do not restart a simulator in an uncertain cwd.
    """
    if not item.exists():
        return
    entries={p.name for p in item.iterdir()}
    require("seal.json" not in entries, "unexpected_seal")
    if "data.json" in entries:
        public.raw_check(folder,item,slot,start)
        if entries==set(RAW):
            return
    old=path(folder,f".interrupted_{slot:02d}_{uuid4().hex}")
    move(item,old,folder)
    if "data.json" in entries:
        item.mkdir()
        for name in RAW:
            src,dst=path(old,name),path(item,name)
            with src.open("rb") as a, dst.open("xb") as b:
                shutil.copyfileobj(a,b)
        public.raw_check(folder,item,slot,start)


def _changed(suite,initial,origin):
    folder,_,_,start,_=_load(suite,initial)
    require(start==origin and
            digest(path(path(folder,"truth"),"sealed.json"))==start["schedule_commit"],
            "source_changed_during_job")


def _promote(folder,item,slot,start,expected):
    target=public.location(folder,slot)
    seal=path(item,"seal.json")
    require(digest(seal)==expected and set(p.name for p in item.iterdir())==
            set(io.FILES)|{"seal.json"} and read(seal)==public.attestation(folder,item,slot,start),
            "invalid_completed_job")
    move(item,target,folder)
    require(digest(path(target,"seal.json"))==expected,"publication_mismatch")


def work(suite,slot,*,initial=None,action="work"):
    folder,driver,ref,start,key=_load(suite,initial)
    target=public.location(folder,slot)
    require(action in ("work","raw","verify-rays"),"job_mode")
    item=path(folder,f".job{slot:02d}")
    with lock(folder,f"job{slot:02d}"):
        if action=="verify-rays":
            plan=_private(folder,ref,start)
            room()
            source=target if target.exists() else item
            _write_raw(folder,source,slot,ref,start,plan,key,verify=True)
            _changed(suite,key,start)
            print("ORIGIN",slot,digest(path(source,"data.json")),flush=True)
            return
        if target.exists():
            print("RETAIN",slot,public.verify_slot(folder,slot,start),flush=True)
            return
        if path(item,"seal.json").exists():
            completed=digest(path(item,"seal.json"))
            _changed(suite,key,start)
            _promote(folder,item,slot,start,completed)
            print("RECOVERED",slot,completed,flush=True)
            return
        plan=_private(folder,ref,start)
        _recover(folder,item,slot,start)
        if not item.exists():
            print("RENDER",slot,"KiB",room(),flush=True)
            _write_raw(folder,item,slot,ref,start,plan,key)
        else:
            public.raw_check(folder,item,slot,start)
        _changed(suite,key,start)
        print("Y8",slot,digest(path(item,"data.json")),flush=True)
        if action=="raw":
            return
        print("BEGIN",slot,"KiB",room(),flush=True)
        before=perf_counter()
        io.core.command([driver/"trial.exe"],item,path(item,"sim.log"))
        elapsed=perf_counter()-before
        _changed(suite,key,start)
        proof=public.attestation(folder,item,slot,start)
        token=publish(item,"seal.json",proof)
        _promote(folder,item,slot,start,token)
        print("SEALED",slot,token,round(elapsed,2),flush=True)


def _emit(folder,start,shard,tokens):
    file,ids=public.scope(folder,shard)
    document=public.envelope(folder,start,shard,[tokens[i] for i in ids])
    return publish(folder,file.name,document)


def finish(suite,*,initial=None,shard=None):
    folder,_,ref,start,key=_load(suite,initial)
    _,ids=public.scope(folder,shard)
    with lock(folder,"publish"):
        require(all(public.location(folder,i).is_dir() for i in ids),"unfinished_scope")
        _private(folder,ref,start)
        tokens={i:public.verify_slot(folder,i,start) for i in ids}
        _changed(suite,key,start)
        if shard is None:
            for group in SHARDS:
                _emit(folder,start,group,tokens)
        result=_emit(folder,start,shard,tokens)
        public.receipt(suite,result,shard=shard)
        if shard is None:
            print("READY",suite,result,flush=True)
        else:
            print("SHARD",suite,shard,result,"frames",N*len(ids),flush=True)
        return result


def status(suite, initial=None):
    folder,_,_,_,key=_load(suite,initial)
    done=[i for i in IDS if public.location(folder,i).is_dir()]
    provisional=[i for i in IDS if path(folder,f".job{i:02d}").is_dir()]
    print("INITIAL",suite,key)
    print("PUBLISHED_DIRECTORIES",len(done),"/",len(IDS),done)
    print("UNPUBLISHED",provisional)
    print("UNSTARTED",[i for i in IDS if i not in done+provisional])
    print("Status names are not verification. Use shard or finish to validate bytes.")


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("init","status","raw","work","verify-rays","shard","finish"))
    p.add_argument("suite")
    p.add_argument("slots",type=int,nargs="*")
    p.add_argument("--initial",help="expected SHA-256 from INITIAL")
    p.add_argument("--num",type=int,default=1,help="one to three independent workers")
    p.add_argument("--index",type=int,default=0,help="worker index, starting at zero")
    a=p.parse_args()
    if a.action in ("raw","work","verify-rays"):
        for i in split(a.num,a.index,a.slots):
            work(a.suite,i,initial=a.initial,action=a.action)
        return
    require((a.num,a.index)==(1,0),"worker_options_only_for_jobs")
    if a.action=="shard":
        require(len(a.slots)==1 and a.slots[0] in SHARDS,"one_pair_of_slots_required")
        return finish(a.suite,initial=a.initial,shard=a.slots[0])
    require(not a.slots,"unexpected_slots")
    if a.action=="init":
        require(a.initial is None, "new_project_only")
        return init(a.suite)
    if a.action=="status":
        return status(a.suite,a.initial)
    return finish(a.suite,initial=a.initial)


if __name__=="__main__":
    main()
