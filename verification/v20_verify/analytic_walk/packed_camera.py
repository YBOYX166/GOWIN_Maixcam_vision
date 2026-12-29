"""Synthetic camera with a genuine 20-bit LIVE payload and the real SIMD restore.

Only the changing crop needs reprojection on this particular pinhole fixture.
Every delivered image is freshly materialized by the receiver's full-frame
decoder. This is not a network or sensor test; the host starts at the boundary
of a reassembled payload, without packet parsing, IOCP or a physical board.
"""
from time import perf_counter
from zlib import crc32

from motion_rig import Projector, PROFILE, PERIOD, live_bytes, wire, np
from geometry_v11.v20 import wire_native
from geometry_v11.v20.cadence.live import _connect


class ProjectedPayload(Projector):
    def __init__(self,seed):
        super().__init__(seed)
        self.decoder=wire_native.Decoder(PROFILE)
        self.decoder.lib=_connect()  # previously verified Win64/SSSE3 library
        self.background=live_bytes(self.left.floor,self.left.trusted,self.left.white)
        if not wire.reliable(self.left.floor,self.left.trusted).all():
            raise ValueError("non_uniform_fixture_background")
        self.timings=[]

    def templates(self,placements):
        self.background=None
        return super().templates(placements)

    def block(self,placement):
        if self.prepared is not None:
            return self.prepared[placement]
        if self.prev!=placement:
            l,q,flags,bounds=self.left.project(placement[0],other=placement[1])
            if flags is not self.left.trusted:
                raise ValueError("unexpected_background")
            x,y,r,b=bounds
            self.cache=(l[y:b,x:r].copy(),q[y:b,x:r].copy(),bounds)
        return self.cache

    def payload(self,placement,history):
        mono,base,(x,y,r,b)=self.block(placement)
        if self.prev!=placement:
            self.packed=self.background.copy()
            self.prev=placement
        near,far=x&~1,(r+1)&~1
        # At odd horizontal boundaries copy the unchanged mate of the pair.
        area=np.s_[y:b,near:far]
        active=np.s_[:,x-near:r-near]
        left=self.left.white[area].copy()
        q=self.left.floor[area].copy()
        flags=self.left.trusted[area].copy()

        def noise(n):
            return self.rng.integers(-n,n+1,(b-y,r-x),dtype="i2")

        left[active]=np.clip(mono+noise(4),0,255)
        q[active]=base+noise(9)
        toss=noise(20)
        flags[active][toss>15]=0x10
        q[active][toss< -18]=65535
        self.packed[y:b,near//2:far//2]=live_bytes(q,flags,left)
        invalid=int(np.count_nonzero((q==0)|(q==65535)))
        excluded=int(q.size-np.count_nonzero(wire.reliable(q,flags)))
        still=None
        if history:
            still=self.left.white.copy()
            still[area]=left
            still.flags.writeable=False
        return crc32(self.packed),invalid,excluded,still

    def decode(self,seq,segment,certificate):
        d=self.decoder
        if d.active is not None or d.data is not None:
            raise ValueError("old_payload")
        d.active=seq
        d.segment=segment
        d.stamp=(round(seq*PERIOD),0,865,865,False)
        d.tail=(*certificate,550123)
        d.start=0.
        d.data=memoryview(self.packed).cast("B")
        frame=d._finish(0.)  # verifies full-payload CRC and counts
        if frame is None:
            raise ValueError("rejected_payload")
        return frame

    def capture(self,seq,placement,history,*,worker=None,segment=0):
        t=perf_counter()
        digest,invalid,excluded,still=self.payload(placement,history)
        mid=perf_counter()
        frame=self.decode(seq,segment,(digest,invalid,excluded))
        self.timings.append((mid-t,perf_counter()-mid))
        if not history:
            return frame,None
        if worker is not None:
            return frame,worker.submit(self.history,frame,placement,still)
        return frame,self.history(frame,placement,still)


def scheduling(cam,deadlines,missing):
    """Quantify backlog without discarding late frames or shifting the clock."""
    seq,a,b,callback=np.array(deadlines).T
    expected=[n+1 for n in range(len(cam.timings)) if n+1 not in missing]
    if not np.array_equal(seq,expected) or not (np.isfinite(deadlines).all()
            and np.all(a>=0) and np.all(b>=a) and np.allclose(b-a,callback)):
        raise ValueError("deadline_history")
    gen,dec=np.array(cam.timings).T*1000
    def metrics(v):
        return np.round(np.percentile(v,[50,95,100]),3).tolist()
    return dict(reassembled_only=True,datagrams=False,simulated_images=len(dec),
                omitted_after_decode=list(missing),producer_ms=metrics(gen),
                restore_ms=metrics(dec),callback_ms=metrics(callback),
                ingress_late_ms=metrics(a),completion_late_ms=metrics(b),
                worst_frame=int(seq[np.argmax(b)]),over_120_ms=int((b>=120.).sum()))
