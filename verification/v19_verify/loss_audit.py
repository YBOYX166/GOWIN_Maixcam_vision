"""Measure erased burst lengths before choosing any parity or pacing change.

Own the dedicated receiver while running. Record only failed block positions,
never pixels. Ignore both partial endpoints. Use only whole validated exposures
for delivered FPS. Do not deliver partial frames even when parity might help.
"""
import argparse
from collections import Counter
from hashlib import sha256
import time

from dev_roll import require, save, np
from prove_live import session
from geometry_v11.v19 import compact, osr3_live
from geometry_v11 import isolated_input
from geometry_v11.v19.throughput import distinct
from receive_sweep import net


def runs(occupied):
    valid = np.frombuffer(occupied, dtype="u1")
    require(np.all(valid<=1),"unexpected block status")
    positions = np.flatnonzero(np.diff(np.r_[True,valid != 0,True].astype("i2")))
    return [(int(a),int(b-a)) for a,b in positions.reshape((-1,2))]


def loss_stats(frames):
    # Changing the parity count changes line rate and may cause extra loss.
    # The fraction below is an optimistic bound on a *single XOR stripe*
    # per residue, assuming all parity datagrams would arrive intact.
    lengths = [count for spans in frames for first,count in spans]
    optimistic = {}
    for width in (4,8,16,32,64,96,128,192,256):
        ok = 0
        for spans in frames:
            blocks = [k%width for a,n in spans for k in range(a,a+n)]
            ok += len(set(blocks))==len(blocks)
        optimistic[str(width)] = ok
    return dict(damaged=len(frames), blocks=sum(lengths), segments=len(lengths),
                spans_per_frame=dict(Counter(len(b) for b in frames)),
                p50_p90_p99_max=(np.percentile(lengths,[50,90,99,100]).round(2).tolist() if lengths else []),
                parity_upper_count=optimistic)


class Record:
    def __init__(self, seconds):
        self.accepted = []
        self.spans = {}
        self.seconds = seconds
        self.start = 0.

    def bind(self):
        self.start = time.perf_counter()

    def is_set(self):
        return time.perf_counter()-self.start>=self.seconds

    def invalidate(self, gen):
        pass

    def next(self, gen, frame, counts):
        self.accepted.append((frame["seconds"],frame["frame_id"]))

    def observe(self, dec):
        advance = dec._start

        def track(seq, skew, stamp):
            if dec.current is not None and 0 < ((seq-dec.current)&0xffffffff)<0x80000000:
                self.spans[dec.current] = bytes(dec.filled)
            return advance(seq,skew,stamp)

        dec._start = track


def run(proof, seconds=35, reader="iocp"):
    require(12<=seconds<=180, "12 to 180 seconds")
    right, geom, grid = session(proof)
    mode = right["transport"]
    key = sha256(grid).hexdigest()
    rx = (osr3_live.publisher(geom.wire, grid, key, reader) if mode == "OSR3" else
          compact.publisher(geom.wire, grid, key, reader, mode))
    events = rx.delivery = Record(seconds)
    events.observe(rx.dec)
    before = net()
    rebinds = isolated_input.pump(rx, events, isolated_input.bound_socket, events.bind)
    after = net()
    require(rx.dec.validated==len(events.accepted) and len(events.accepted)>2
            and not rx.failure and not rebinds, "unstable receiver")
    measured = distinct(events.accepted, events.start, events.start+seconds)
    first = events.accepted[0][1]
    span = (events.accepted[-1][1]-first)&0xffffffff
    require(1<=span<=seconds*70, "capture reset")
    broken = {i:runs(b) for i,b in events.spans.items() if ((i-first)&0xffffffff)<span}
    holes = span+1 - len(events.accepted) - len(broken)
    require(holes>=0 and all(bool(v) for v in broken.values()), "invalid loss count")
    stats = loss_stats(broken.values())
    print(mode,"deliver",measured["average_hz"],"min10",measured["min_count"],
          "skips",measured["skipped"],"whole/expired",holes,"captured",len(events.accepted))
    print(stats)
    save("bursts",dict(proof=proof, mode=mode, seconds=seconds, timing=measured, missing=holes,
                       observed=stats, ranges=broken, images=False, native=rx.details(),
                       port_counters_including_endpoints={k:v-before[k] for k,v in after.items() if k in before}))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("proof")
    cli.add_argument("--seconds",type=int,default=35)
    cli.add_argument("--reader",choices=("direct","iocp","wide"),default="iocp")
    run(**vars(cli.parse_args()))
