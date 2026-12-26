"""One-pass planar extraction must preserve independent packed verification."""
import time
from dev_roll import np, require
from geometry_v11 import measure
from geometry_v11.v19 import fast_track as fast


def packet(k):
    # Independent little-endian words include invalid and edge-of-range Q6.
    generator = np.random.default_rng(871+k)
    raw = generator.integers(0,256,(*fast.SHAPE,7),dtype="u1")
    raw[0,:5,4:6] = [[0,0],[1,0],[255,23],[0,24],[255,255]]
    raw[-1,-1]=[0xAB,0xCD,0x61,0x79,0x34,0xA2,0xFF]
    blob=raw.tobytes()
    frame=dict(raw=blob)
    for key,t,offset in fast.LAYOUT:
        frame[key]=np.ndarray(fast.SHAPE,t,blob,offset,(fast.WIDTH*7,7))
    return frame


def run():
    kernels=fast.connect()
    require(kernels is not None,"run fast_track.build() in this workspace first")
    reference=packet(0)
    for field in ("raw",*[key for key,_,_ in fast.LAYOUT]):
        bad=reference[field][::-1] if field=="raw" else reference[field].copy()
        fake=dict(reference,**{field:bad})
        require(kernels.unpack(fake) is None,"detached packed view")
    require(kernels.unpack(dict(reference,raw=reference["raw"][:-1])) is None,"short")
    require(kernels.unpack(dict(reference,raw=bytearray(reference["raw"]))) is None,"mutable")
    unpacked=kernels.unpack(reference)
    for k,_ in enumerate(unpacked):
        altered=list(unpacked)
        bad=altered[k]=altered[k].copy()
        bad[-1,-1]^=1
        bad.flags.writeable=False
        require(not kernels.scan(reference,altered).attached,"unchecked channel")
    require(unpacked[2][-1,-1]==0xA234,"endianness")
    for count in range(16):
        frame=packet(count)
        a=measure.planes(frame)
        b=kernels.unpack(frame)
        for x,y in zip(a,b,strict=True):
            require(x.dtype==y.dtype and y.flags.c_contiguous and not y.flags.writeable and
                    not np.shares_memory(x,y) and np.array_equal(x,y),"copy mismatch")
        require(kernels.scan(frame,a)==kernels.scan(frame,b),"scan mismatch")
    print("PASS full 16 x 640 x 480, 4 channel faults, 9 invalid inputs")
    # Local serial timing control. Alternation compensates start-up and clocks.
    order=(measure.planes,kernels.unpack)
    clocks=[[],[]]
    for count in range(120):
        if count%8==0:
            frame=packet(count+100)
        for j in (count%2,1-count%2):
            # GetThreadTimes can have 15.625 ms granularity on Windows.
            # QPC measures the requested call including any scheduling delay.
            start=time.perf_counter_ns()
            data=order[j](frame)
            elapsed=time.perf_counter_ns()-start
            if count>=12:
                clocks[j].append(elapsed*1.e-6)
            require(kernels.scan(frame,data).attached,"timed input detached")
    print("wall ms, median/p95",np.round(np.percentile(clocks,[50,95],axis=1).T,4).tolist())


if __name__=="__main__":
    run()
