"""Diagnostic OHX1 over local OSH4 traffic, never a production input."""
import ctypes as ct
from hashlib import sha256
import os
from pathlib import Path
from struct import pack
import subprocess
import sys
import tempfile
from zlib import crc32

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT/".sim_out/v20/express"
sys.path[:0] = [str(HERE.parent/"cadence"), str(HERE.parent)]
from cadence import source as old
from compact.reference import generate
from fixture import pack as compact, packets, crc, w, np
from geometry_v11.v20.calibration import warp

PERIOD, TIME_NAMES, require, digest = old.PERIOD, old.TIME_NAMES, old.require, old.digest
BASE = old.BASE
DIAG = w.Profile(0x06000001, 1, 0x11223344, False, ("192.0.2.1",52010))
BATCH=8*1980
SENDER_SHA="be8e46eba9d9b4911ae65458d186cae2c33bad54e4fd425d0f0aee257746319a"
GRID_SHA="b3586e42eab28b2ea0c678d3bc694964cf1c0073bdc69c695495b211289b7efd"


def recipe():
    src=HERE.parent/"cadence/sender.cpp"
    require(digest(src)==SENDER_SHA, "review changed sender before use")
    code=src.read_text("utf-8")
    # Preserve the original host timer, endpoint checks, LIVE stamps,
    # CRC, order, quota and no-catch-up rules. 82*192+96 = 8*1980.
    for marker, change in (
        ("u32 count; u32 seq; };","u32 count; u32 seq; const byte* receipt; };"),
        ("sizeof(Job)==24", "sizeof(Job)==32"),
        ("!j.replay || j.count!=192", "!j.replay || (j.count!=192 && j.count!=96)"),
        ("        first_deadline=start+PERIOD*hz;", """
        if(j.receipt){
            if(std::memcmp(j.receipt,"OHA4",4))return -8;
            int nbytes=send(s,reinterpret_cast<const char*>(j.receipt),44,0);
            if(nbytes!=44)return -7;
            ++summary->count;
            ++summary->blocks;
            a.last=now()/hz;
        }
        first_deadline=start+PERIOD*hz;""")):
        require(code.count(marker)==1,"unexpected cadence ABI")
        code=code.replace(marker,change)
    # In-memory differential check of the same Slot::load used by pace().
    return (code + """
extern "C" __declspec(dllexport) int materialize(const Job* job, byte* dest, u32 size){
    if(!job || !dest || !job->live || size!=1992*LEN ||
       (job->count && (!job->replay || (job->count!=192 && job->count!=96))))return -1;
    Slot slot;
    slot.load(*job);
    auto count=LIVE+job->count;
    std::memcpy(dest,slot.data.data(),count*LEN);
    return int(count);
}
""").encode()


def build():
    require(OUT==OUT.resolve(), "redirected_output")
    OUT.mkdir(parents=True,exist_ok=True)
    code=recipe()
    wire=BASE/"wire_native.cpp"
    key=sha256(code+wire.read_bytes()).hexdigest()[:20]
    dll=OUT/("local_"+key+".dll")
    sig=dll.with_suffix(".sha256")
    if not dll.exists() and not sig.exists():
        gcc=Path(os.environ.get("PG200_MINGW","D:/computer/mingw64/bin"))/"g++.exe"
        with tempfile.TemporaryDirectory(dir=OUT) as tmp:
            src=Path(tmp)/"express.cpp"
            src.write_bytes(code)
            result=Path(tmp)/dll.name
            env=dict(os.environ,TEMP=tmp,TMP=tmp,TMPDIR=tmp)
            subprocess.run([gcc,"-std=c++17","-O3","-static","-shared","-Wall",
                "-Wextra","-Werror","-Wl,--no-insert-timestamp","-I"+BASE.as_posix(),
                src,"-lws2_32","-o",result],timeout=120,check=True,env=env,
                creationflags=subprocess.CREATE_NO_WINDOW)
            require(sha256(recipe()+wire.read_bytes()).hexdigest()[:20]==key,"recipe_changed")
            result.rename(dll)
            with sig.open("x",encoding="ascii") as fp:
                fp.write(digest(dll))
    require(dll==dll.resolve() and sig==sig.resolve() and digest(dll)==sig.read_text().strip(),
            "unverified_local_binary")
    return dll


class Job(ct.Structure):
    _fields_=old.Job._fields_+[("control",ct.c_void_p)]


def status(burst, done, seq):
    # Simulated UART receipt. Sent separately and never included in image
    # counts. Its source address is the synthetic sensor, not the proxy.
    header=pack(">4sBBBBIIIIHHBBBBII",b"OHA4",0 if done else 3,0,2,
                0x77 if done else 0x3e,DIAG.session_id,DIAG.cfg_epoch,DIAG.calib_id,
                0xc0000201,DIAG.peer[1],0,0,8 if done else 0,8 if done else 0,0,
                seq,burst if done else burst-1)
    return bytearray(crc(header))


def expose(frame):
    return bytearray(b"".join(packets(compact(frame,False),profile=DIAG,dt=-104)))


def grid():
    body=np.repeat(np.stack([warp.X*16,warp.Y*16],axis=-1)[:,:,None],
                   2,axis=2).astype("<i2").tobytes()
    require(sha256(body).hexdigest()==GRID_SHA,"grid_bytes")
    return body



class ExpressSource:
    """The three early sets are independent of subsequent LIVE patterns."""
    def __init__(self,binary,initial,later,empty,periods,first=0,visits=3):
        require(binary==build(), "unrecognized_transmitter")
        require((initial,later,empty)==("center_near","moving_a","center_near"),
                "only_pinned_synthetic_samples")
        require(visits in (1,3) and first in (0,3,6) and 105<=periods<=2500,"configuration")
        self.grid,self.grid_sha,self.profile=grid(),GRID_SHA,DIAG
        self.starts=[11+(periods-24)//3*i for i in range(visits)]
        require(self.starts[-1]+8+83<=periods-10 and
                all(j-i>92 for i,j in zip(self.starts,self.starts[1:])), "replay_overlap")
        self.periods=periods
        self.camera=None
        self.inputs,self.history_crc=[],{}
        src=[]
        for j,start in enumerate(self.starts):
            k=first+j
            imgs,meta,token=old.compare.read(initial,k)
            more,probe=old.follow.read(later,k,initial)
            if self.camera is None:
                self.camera=meta["cam"]
            require(meta["cam"]==probe["cam"]==self.camera and meta["q6"]!=probe["q6"]
                    and meta["inputs"]!=probe["inputs"] and len(imgs)==len(more)==8,
                    "reused_or_unrelated_exposures")
            early,after,body=[],[],bytearray()
            self.inputs.append(dict(early=meta["q6"],late=probe["q6"],token=token))
            for i,(a,b) in enumerate(zip(imgs,more,strict=True)):
                early.append(expose(a))
                after.append(expose(b))
                seq=start+i
                self.history_crc[seq]=crc32(a)
                body.extend(b"".join(generate(a,profile=DIAG,seq=seq,tick=old.tick(seq),
                    dt=-104,ll=865,lr=865,grid=crc32(self.grid),burst=j+1,slot=i,age=647333)))
            require(len(body)==BATCH*w.LENGTH,"ohx1_payload")
            src.append((early,body,after))
            del imgs,more,a,b
        demo,info,_=old.compare.read(empty,12)
        require(info["cam"]==self.camera,"empty_camera")
        removed=expose(demo[0])
        self.inputs.append(dict(empty=info["q6"]))
        del demo
        self._prepare(binary,src,removed)

    def _prepare(self,binary,src,removed):
        self.dll=ct.CDLL(str(binary))
        self.dll.pace.argtypes=[ct.c_uint64,ct.POINTER(Job),ct.c_uint32,ct.POINTER(old.Span),
                               ct.POINTER(old.Summary),ct.c_uint32]
        self.dll.pace.restype=ct.c_int
        self.dll.materialize.argtypes=[ct.POINTER(Job),ct.c_void_p,ct.c_uint32]
        self.dll.materialize.restype=ct.c_int
        controls={}
        for i,start in enumerate(self.starts):
            controls[start-1]=status(i+1,False,start-1)
            controls[start+90]=status(i+1,True,start+90)
        self.keep=(src,removed,controls)
        self.jobs=(Job*self.periods)()
        self.spans=(old.Span*self.periods)()
        self.crcs=[]
        choice=pos=0
        for seq in range(1,self.periods+1):
            if choice+1<len(self.starts) and seq==self.starts[choice+1]:
                require(pos==BATCH,"unfinished_history")
                pos=0
                choice+=1
            dt=seq-self.starts[choice]
            early,body,after=src[choice]
            buf=(removed if seq>self.periods-10 else early[dt] if 0<=dt<8 else after[(dt-8)%8])
            quota=min(192,BATCH-pos) if dt>=8 else 0
            ptr=old.address(body)+pos*w.LENGTH if quota else 0
            control=old.address(controls[seq]) if seq in controls else 0
            self.jobs[seq-1]=Job(old.address(buf),ptr,quota,seq,control)
            pos+=quota
            self.crcs.append(int.from_bytes(buf[-1300:-1296],"big"))
        require(pos==BATCH and len(set(self.crcs))==16*len(self.starts)+1,"template_diversity")

    def materialize(self,seq):
        require(1<=seq<=self.periods,"carrier")
        slot=bytearray(1992*w.LENGTH)
        count=self.dll.materialize(ct.byref(self.jobs[seq-1]),old.address(slot),len(slot))
        require(count==w.LIVE+self.jobs[seq-1].count,"carrier_size")
        return memoryview(slot)[:count*w.LENGTH],self.keep[2].get(seq)

    def launch(self,tx,gentle=True):
        summary=old.Summary()
        require(tx.getpeername()[0]==tx.getsockname()[0]==old.HOST,"localhost_only")
        result=self.dll.pace(tx.fileno(),self.jobs,self.periods,self.spans,summary,int(gentle))
        require(result==0,"express_send_"+str(result))
        require(summary.count==self.periods*w.LIVE+len(self.starts)*(BATCH+2),"packet_total")
        return {field:getattr(summary,field) for field,_ in summary._fields_}
