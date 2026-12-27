"""Small STILL decoder comparison on synthetic bytes, not a throughput test."""
from statistics import median
from time import perf_counter_ns

from test_staged import TEST, BatchedDuplex, StagedDuplex, CompiledDuplex, build_accel, memory
from fixture import batches, pack, packets, pattern, w
from geometry_v11.v20 import wire_native as fast


def verify(reader,src):
    # 14 historical packets per read approximates a mixed 128/140-packet
    # batch. Keep the same original timestamps and packet bytes on both sides.
    calls=[]
    frames=[]
    for i in range(0,w.STILL,14):
        buf=fast.Buffer()
        count=min(14,w.STILL-i)
        for j in range(count):
            off=j*fast.STRIDE
            data=src[i+j]
            fast.ABI.pack_into(buf,off,1.+(i+j)*.000125,len(data),1)
            view=memoryview(buf).cast("B")
            k=off+fast.ABI.size
            view[k:k+len(data)]=data
        start=perf_counter_ns()
        out=reader.batch(buf,count)
        calls.append((perf_counter_ns()-start)*1.e-6)
        if out and i+count!=w.STILL:
            raise ValueError("early publication")
        frames.extend(out)
    if len(frames)!=1:
        raise ValueError("unverified frame")
    return frames[0],(calls[-1],max(calls[:-1]),sum(calls))


def run():
    memory()
    build_accel()
    records={k:[] for k in (BatchedDuplex,StagedDuplex,CompiledDuplex)}
    for i in range(6):
        src=tuple(packets(pack(pattern(301+i),True)))
        order=list(records)
        order=order[i%3:]+order[:i%3]
        result=[]
        for typ in order:
            f,cost=verify(typ(TEST),src)
            result.append((f.crc,f.trusted.tobytes(),f.pixels.tobytes()))
            records[typ].append(cost)
        if not result[0]==result[1]==result[2]:
            raise ValueError("mismatch")
        del result,src,f
    print("Synthetic only, 6 frames each, median (ms): tail / worst interior / aggregate")
    for typ,rows in records.items():
        print(typ.__name__,*[round(median(c),4) for c in zip(*rows,strict=True)])


if __name__=="__main__":
    run()
