"""In-memory sender -> receiver differential. No port or FPS claims."""
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import json
import sys
from time import perf_counter

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/"cadence"),str(HERE.parent)]
from express import source as s
from express.source import w,np,require
from geometry_v11.v20.express import ExpressDuplex
from geometry_v11.v20 import wire_native as fast
import cv2

PORT=("127.0.0.1",52011)
CELL=np.dtype([("t","<f8"),("size","<u4"),("match","<u4"),("data","u1",1440)])
assert CELL.itemsize==fast.STRIDE


def submit(dec,blob,control=None):
    buf=fast.Buffer()
    dst=np.frombuffer(buf,CELL)
    dst["match"]=1
    for k in range(0,len(blob),fast.BATCH):
        piece=blob[k:k+fast.BATCH]
        m=len(piece)
        dst["size"][:m]=w.LENGTH
        dst["data"][:m,:w.LENGTH]=piece
        if control is not None and k+m>=len(blob) and m<fast.BATCH:
            dst["size"][m]=44
            dst["data"][m,:44]=np.frombuffer(control,"u1")
            m+=1
            control=None
        dst["t"][:m]=perf_counter()
        yield from dec.batch(buf,m)
    if control is not None:
        dst["size"][0]=44
        dst["data"][0,:44]=np.frombuffer(control,"u1")
        dst["t"][0]=perf_counter()
        yield from dec.batch(buf,1)


def events(source,seq):
    u,c=source.materialize(seq)
    data=np.frombuffer(u,"u1").reshape(-1,w.LENGTH)
    full=data[:,44]&2!=0
    require((data[full,:4].view(">u4")==0x4f485831).all(),"legacy_still_not_allowed")
    require(full.sum()==source.jobs[seq-1].count,"history_count")
    return data,full,c


def check(scenario,src):
    d=ExpressDuplex(replace(src.profile,peer=PORT),src.grid,src.grid_sha,1)
    h=sha256()
    ctr=0
    live=[]
    try:
        for seq in range(10,162):
            data,full,c=events(src,seq)
            if seq==10 and scenario=="bad_control":
                c=c.copy()
                c[-1]^=1
            if full.any() and scenario=="reorder_loss":
                # Reverse OHX1 packets in this carrier, erase exactly one
                # data packet in the first stripe of each source image.
                data[full]=data[full][::-1]
                missing=full&(data[:,8]==0)&(data[:,9]==0)
                data[missing,-1]^=1
            if seq==13 and scenario=="gap":
                continue
            for f in submit(d,data,c):
                if f.full:
                    require(f.seq==11+ctr and f.crc==src.history_crc[f.seq],"wrong_slot")
                    h.update(f.pixels.tobytes())
                    ctr+=1
                else:
                    require(f.seq==seq and f.crc==src.crcs[seq-1],"wrong_live")
                    live.append(seq)
            if scenario=="stale" and seq==18:
                d.expire(d.latest.complete_s+.121)
            if ctr==8 or d.failure:
                break
        if scenario in ("bad_control","gap","stale"):
            require(d.failure and ctr==0,"failure_admitted")
        else:
            require(not d.failure and ctr==8 and h.hexdigest()==src.inputs[0]["early"],
                    ("decoded",d.failure,ctr,h.hexdigest()))
            fec=d.records[0]["fec"]
            # Each reordered final stripe may become decodable before
            # its last (redundant) original arrives.
            require(fec["erasure"]==8 and fec["recovered"]>=8,"fec")
        return dict(scenario=scenario,count=ctr,live=len(live),error=d.failure,
                    sha=h.hexdigest() if ctr else None,staged=dict(d.staged),
                    packets=d.records[0]["fec"] if ctr else None)
    finally:
        d.close()


def main():
    cv2.setNumThreads(1)
    src=s.ExpressSource(s.build(),"center_near","moving_a","center_near",230,0,1)
    report=[check(name,src) for name in ("bad_control","gap","stale","reorder_loss")]
    print(report)
    (s.OUT/"differential.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
