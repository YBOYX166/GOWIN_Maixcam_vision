"""Optional memory-only differential through the production experimental decoder.

Needs an existing, verified V20 host decoder. No DLL builds, camera input,
ports, material data, persistence or timing claims. Source is a dark empty
laboratory fixture, not an optical dataset.
"""
from hashlib import sha256
from pathlib import Path
import sys
from zlib import crc32

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from express.differential import submit, ExpressDuplex
from express.source import grid, GRID_SHA, DIAG, status, old, generate
from fixture import pack, packets, w
from geometry_v11.v20 import trackproof as tp
from geometry_v11.v20.trackproof import contract
from test_trackproof import P, CAM


def carrier(payload, seq):
    data = packets(payload,seq=seq,tick=old.tick(seq),profile=DIAG,dt=-104)
    return np.frombuffer(b"".join(data),"u1").reshape(-1,w.LENGTH)


def make():
    a = np.zeros((w.HEIGHT,w.WIDTH),w.DTYPE)
    a["conf"][4,:256] = np.arange(256)
    a["disp_q"][5,2:5] = [6143,65535,0]
    a["raw_left"][:-1,:-1] = 10
    a["raw_right"][:-1,:-1] = 11
    early, native, history = [], [], []
    native_crc, live_crc = [], []
    for seq in range(10,22):
        for k in ("raw_left","raw_right"):
            a[k][0,0] = seq if k=="raw_left" else seq+33
        a["left"] = a["raw_left"]
        a["right"] = a["raw_right"]
        # The exposure tag only makes wire duplicates observable. It does
        # not describe a box, an answer or an estimated physical distance.
        a["left"][10,10+seq] = a["raw_left"][10,10+seq] = 32
        a["disp_q"][6,seq] = 1234
        payload = pack(a,False)
        early.append(carrier(payload,seq))
        if seq>=11:
            live_crc.append(payload[1][0])
        if 11<=seq<=18:
            native.append(sha256(a).hexdigest())
            native_crc.append(crc32(a))
            it=generate(a,profile=DIAG,seq=seq,tick=old.tick(seq),dt=-104,ll=864,lr=864,
                        grid=crc32(grid()),burst=1,slot=seq-11,age=647333)
            buf=np.frombuffer(b"".join(it),"u1").reshape(-1,w.LENGTH)
            # Reverse the packet order and remove one slot in the first
            # stripe. Keep the real complete source digest as the oracle.
            history.append(buf[:0:-1])
    return early, native, np.concatenate(history), payload, native_crc, live_crc


def main():
    cv2.setNumThreads(1)
    early, native, history, empty, native_crc, live_crc = make()
    source=sha256("".join(native).encode("ascii")).hexdigest()
    receiver=ExpressDuplex(P,grid(),GRID_SHA,1)
    burst, witness, tail = [], [], []
    pos=0
    try:
        for seq in range(10,101):
            data = early[seq-10] if seq<22 else carrier(empty,seq)
            control=status(1,False,seq) if seq==10 else None
            if seq>=19 and pos<len(history):
                # Synthetic acceleration, no rate or latency inference.
                n=min(1500,len(history)-pos)
                data=np.concatenate([data,history[pos:pos+n]])
                pos+=n
                if pos==len(history):
                    control=status(1,True,seq)
            for f in submit(receiver,data,control):
                if f.full:
                    burst.append(f)
                elif 11<=f.seq<=18:
                    witness.append(tp.mark(f))
                elif 19<=f.seq<=21:
                    tail.append(f)
            if receiver.failure:
                raise RuntimeError(receiver.failure)
            if len(burst)==8:
                break
        if [sha256(f.pixels).hexdigest() for f in burst]!=native:
            raise AssertionError("native_vs_sender")
        record=receiver.records[-1]
        if record["fec"]["recovered"]!=8:
            raise AssertionError("fec_count")
        shot=contract.bind(P,burst,witness,tail,record,())
        if not all(set(f)=={"disp_q","conf"} for f in shot.images[8:]):
            raise AssertionError("invented_fields")
        failures={}
        for method in ("upright","extent"):
            book=tp.Book(P,CAM,grid_sha=GRID_SHA,source=source,detector=method)
            out=book.add(burst,witness,tail,record=record,native_crc=native_crc,live_crc=live_crc)
            if (out["model"] is not None or out.get("stop")!=1 or
                    not out.get("evidence",{}).get("source_crc_verified")):
                raise AssertionError(("expected_geometric_refusal",out.get("reason")))
            failures[method]=out["reason"]
        print("PASS",len(burst),"native",len(tail),"live",record["join"],record["fec"],
              "empty refused",failures)
    finally:
        receiver.close()


if __name__=="__main__":
    main()
