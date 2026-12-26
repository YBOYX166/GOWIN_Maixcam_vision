"""Feed the complete Guard42 synthetic DVP transactions to the shipping decoder.

Works on completed, content-verified simulations. Accepts no network stream.
Do not write raw data, endpoint identities, maps, or any images to the result.
"""
import argparse
import ctypes as ct
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

from dev_roll import np, require, save
import board19_osr3_packets as pin
import test_osr3_input as source
from geometry_v11 import support_profile
from geometry_v11.quality.cloud_profile import CloudWire
from geometry_v11.quality import cloud_input
from geometry_v11.v19 import osr3_live as relay

d = pin.design
m = pin.model


def replay(run, cases):
    project = d.run_path(run)
    identity = m.audited(project)
    _, spec, stimulus = m.fixture(project)
    earlier, _, long, _ = m.prior()
    maps, coeff = pin.old.optical(d.PARENT)
    endpoint, _ = d.binding(pin.raw(d.PARENT/"src"/d.CORE))
    boot = bytes.fromhex(pin.raw(d.PARENT/"src/grid_boot.hex").decode("ascii"))
    grid = b"".join(boot[k*1034+8:min(k*1034+1032,len(boot)-2)] for k in range(10))
    require(boot == b"".join(pin.old.cp.grid_datagrams(grid,99)), "grid")
    normal = d.pinned(d.PINS/"0/packets.bin", earlier["tests"][0]["frames"])
    control = np.frombuffer(normal,"u1").reshape(5,1280,1366)
    ref = pin.wire.HEAD.unpack_from(normal,50)
    geom = SimpleNamespace(wire=CloudWire(calib_id=ref[6],epoch=99,swap=bool(ref[10]&16),constants=coeff))
    version = relay.versions("iocp","OSR3")
    results=[]
    require(cases and len(cases)==len(set(cases)), "distinct cases required")
    for tag in cases:
        continuous = tag=="stream"
        case = tag if continuous else int(tag)
        expected = long if continuous else earlier["tests"][case]
        prior = d.STREAM if continuous else d.PINS/tag
        oldtrace = d.pinned(prior/"trace.txt",expected["trace"])
        before = d.pinned(prior/"packets.bin",expected["wire" if continuous else "frames"])
        trace, blob, token = pin.evidence(project,identity,case,spec,stimulus)
        count = 50 if continuous else len(expected["accepted"])
        events,row = pin.timings(trace,oldtrace,count,continuous)
        if case==0:
            require([t for t, in events["MAC"]]==pin.pacing.expected()[0], "grant trace")
        a = np.frombuffer(before,"u1").reshape(-1,1366)
        b = np.frombuffer(blob,"u1").reshape(-1,d.BYTES)
        pairs = {r[0]:r[3] for r in events["PAIR"]}
        p=q=0
        ids=[]
        rx=relay.publisher(geom.wire,grid,sha256(grid).hexdigest(),"iocp")
        memory=(ct.c_uint8*cloud_input.LENGTH)()
        rx.delivery=cloud_input.Delivery(memory,source.ref.Local())
        require(Path(rx.lib._name)==relay.ready3.DLL,"queue mismatch")
        delivered=0
        for i in range(50 if continuous else 5):
            seq=row["accepted"][0]+i
            full=seq in row["accepted"]
            old_n=1280 if full else expected["interrupted"]
            n=d.COUNT if full else row["interrupted"]
            previous=a[p:p+old_n]
            current=b[q:q+n]
            p+=old_n
            q+=n
            if not n:
                continue
            proof=pin.frame(current,seq,endpoint,previous,previous if full else control[i],
                            full,pairs[seq],maps,coeff)
            source.ref.submit(rx,[x[50:-4].tobytes() for x in current], 1+i*(642512/27000000.),step=149)
            if full:
                ids.append(seq)
                require(rx.ring and rx.ring[-1]["frame_id"]==seq, "missing native frame")
                f=rx.ring[-1]
                support_profile.verify_support(f["disp_q"],f["conf"])
                require(proof["crc"]==f["crc32"] and f["certificate"]["tick"]==pairs[seq]
                        and f["xyz8"]==current[:-1,82:178].tobytes(), "wrong OSR3 output")
                compact=previous[:,162:-4].reshape(-1,5)
                require(f["raw"]==pin.restore(compact,maps).tobytes(), "pixel mismatch")
            require(rx.dec.validated==len(ids), "unexpected prefix or missing frame")
            link=rx.delivery.link
            while link.data:
                msg=link.data.popleft()
                if msg[0]=="frame":
                    delivered+=1
                    link.send((msg[3],msg[4]))
                else:
                    require(msg[0]=="reset","unrecognized event")
            rx.delivery.poll()
        require(p==len(a) and q==len(b)==row["packets"] and ids==row["accepted"]
                and delivered==len(ids)==count and not rx.delivery.relay_loss,"packet accounting")
        r=dict(case=tag,execution=token,frames=delivered,packets=q,partial=row["interrupted"],
               fifo=row["fifo"],scans=row["scans"],peak_1ms=row["peak_1ms"])
        results.append(r)
        print("verified",tag,"frames",delivered,"packets",q,"incomplete packets",row["interrupted"],
              "fifo",r["fifo"],flush=True)
    require(identity==m.audited(project) and version==relay.versions("iocp","OSR3"),"version drift")
    n=sum(x["frames"] for x in results)
    save("pins_to_host",dict(run=run,model=identity,receiver=version,rows=results,frames=n,
         pixels=n*640*480,slots=n*12792,physical=False,simulated=True,images=False,
         source=pin.sha(Path(__file__).read_bytes())))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run")
    p.add_argument("cases",nargs="+",choices=(*list("01234567"),"stream"))
    replay(**vars(p.parse_args()))
