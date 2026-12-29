"""Paced loopback through the real three-stop controller, without a board.

The data source runs independently of callback progress. Queues and latency
limits are fail-closed. A host callback is not a displayed or measured frame.
"""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from hashlib import sha256
import json
import sys
from threading import Event
from time import perf_counter as clock

import loopback_udp as udp
from triple_walk import (BatchFeed, Transfer, PROFILE, N, MODES, SEED, room, w, native,
                         decisions, schedule, require, check, np, STEP, ingress_memory)


class Wire(BatchFeed):
    def __init__(self, source, profile):
        super().__init__(source, profile=profile, observed_type=udp.Captured)
        self.digest = sha256()
        self.scratch = np.empty((native.BATCH,w.LENGTH),"u1")
        self.last = 0.
        self.peak_batch = self.calls = 0
        self.max_queue = 0.

    def checked_live(self, frame, carrier):
        decoder = self.io.live
        receipt = decoder.receipt
        require(receipt is not None and carrier is None, "unverified_frame")
        c = self.source.consume(frame.seq, decoder.verified, receipt)
        decoder.receipt = decoder.verified = None
        return c, receipt

    def process(self, n, taken, observer):
        cells = np.frombuffer(self.buf, udp.CELL, count=n)
        times = cells["time"]
        require(self.last <= times[0] <= times[-1] <= taken+.002 and
                np.all(times[:-1] <= times[1:]), "iocp_order")
        self.last = float(times[-1])
        self.calls += 1
        self.peak_batch = max(self.peak_batch,n)
        self.max_queue = max(self.max_queue,taken-float(times[0]))
        controls = int(np.count_nonzero(cells["size"] == 44))
        self.controls += controls
        self.packets += n-controls
        frames = self.io.batch(self.buf,n)
        decoded = clock()
        require(not self.io.failure,self.io.failure)
        udp.digest_batch(self.digest,cells,self.scratch)
        for f in frames:
            event = self.accept(f,None)
            if f.full:
                observer.disclose(*event)
            else:
                require(f.seq == len(observer.rows)+1 and f.first_s <= f.complete_s <= taken+.002,
                        "live_order")
                t = Arrival(f.seq,f.first_s,f.complete_s,taken,decoded,clock())
                observer.dispatch(f.seq,[event],t,lambda:None)
                if f.seq % 16 == 0:
                    self.peak = max(ingress_memory(f.seq),self.peak)


@dataclass
class Arrival:
    seq: int
    first: float
    received: float
    dequeued: float
    decoded: float
    ready: float
    taken: float = 0.
    staged: float = 0.
    observer: float = 0.
    callback: float = 0.
    post: float = 0.


def validate_wire(sent, feed, stats, high):
    require(high < udp.CAPACITY and not stats["partial"] and not stats["unexpected"]
            and stats["packets"] == sent["packets"] == feed.packets+feed.controls
            and sent["wire_sha256"] == feed.digest.hexdigest()
            and feed.source.expected.empty() and not feed.io.failure, "udp_stream_changed")


def host_clock(rows, spans):
    require(len(rows)==len(spans)==N, "incomplete")
    for seq,(t,s) in enumerate(zip(rows,spans),1):
        require(seq == t.seq and t.first <= t.received <= t.dequeued+.002
                and t.dequeued <= t.decoded <= t.ready <= t.taken <= t.staged
                <= t.observer <= t.callback <= t.post and s.anchor <= t.first+.002
                and t.callback-t.received < .120, "host_times")
    stats = {}
    for a,b in (("first","received"),("received","dequeued"),("dequeued","decoded"),
                ("decoded","ready"),("observer","callback"),("received","callback"),
                ("first","callback")):
        stats[a+"_to_"+b] = udp.describe([1000*(getattr(r,b)-getattr(r,a)) for r in rows])
    return dict(ingress=udp.rates([r.received for r in rows]),
                anchor_to_callback=udp.describe([1000*(r.callback-s.anchor) for r,s in zip(rows,spans)]),
                ms=stats)


def pump(s, poses, rx, tx, wire, observer, lib):
    stop = Event()
    deadline = clock()+28.
    collector = udp.Collector(lib,rx,tx)
    sent = None
    try:
        with ThreadPoolExecutor(1,"local-instrument") as pool:
            future = pool.submit(s.launch,tx,rx.getsockname(),stop,deadline,poses)
            try:
                while clock() < deadline:
                    if sent is None and future.done():
                        sent, spans = future.result()
                    n = collector.read(wire.buf)
                    t = clock()
                    if n < 0:
                        raise OSError(-n,"iocp_receive")
                    if n:
                        wire.process(n,t,observer)
                    else:
                        wire.io.expire(t)
                    require(not wire.io.failure,wire.io.failure)
                    if sent and wire.packets+wire.controls >= sent["packets"]:
                        break
                else:
                    raise TimeoutError("loopback_overrun")
            finally:
                stop.set()
    finally:
        peak = collector.close()
    validate_wire(sent,wire,collector.stats,peak)
    return dict(sender=sent, ring_peak=peak, batches=wire.calls, batch_max=wire.peak_batch,
                oldest_datagram_delay_ms=round(1000*wire.max_queue,3),
                **host_clock(observer.rows,spans))


def run(name, branch, reference, *, allow_udp=False):
    require(allow_udp is True and branch in ("clean","burst"), "local_test_only")
    check(name,reference)
    require(reference["branch"] == "direct","direct_reference")
    from air_sender import AirSource
    room()
    lib = udp.ingress.library()
    source = AirSource(SEED,fault=branch)
    poses = schedule(source,name)
    with udp.sockets() as (rx,tx):
        profile = replace(PROFILE,peer=tx.getsockname())
        wire = Wire(source,profile)
        try:
            app = Transfer(source, name, profile=profile)
            try:
                net = pump(source, poses, rx, tx, wire, app, lib)
                details = wire.evidence()
            except Exception as err:
                # Never publish partial results, nor leave motion permission live.
                sent = len(source.events)
                state = dict(sent=sent, completed=wire.frames, callbacks=len(app.rows),
                             images=wire.images, reason=wire.io.failure or app.engine.failure or str(err),
                             oldest_ms=round(wire.max_queue*1.e3,2), visits=len(wire.io.records))
                app.engine.cut(state["reason"])
                print("INTERRUPTED",json.dumps(state,sort_keys=True),file=sys.stderr,flush=True)
                raise
            finally:
                app.engine.close()
        finally:
            wire.io.close()
    src = source.report()
    require(not app.engine.failure and not wire.io.failure,"late_failure")
    result = dict(analytic_only=True, socket=True, device=False, display=False, firmware=False,
                  statistical_accuracy=False, authorized=False, loopback=net,
                  branch=branch, mode=MODES[name], seed=SEED, grid=source.grid_sha,
                  history_service="OHX1_join",commands=app.commands,
                  joins=[r["join"]["matched"] for r in wire.io.records],
                  live_digest=app.live.hexdigest(), history_digest=app.history.hexdigest(),
                  native_sha256=src["native_sha256"],source=src,ingress=details,
                  **decisions(app.engine,app.rows,app.states,app.observed),
                  peak_mib=max(room(),wire.peak))
    return result, check(name,result,reference,loopback=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--run",action="store_true",help="open ephemeral localhost UDP ports")
    parser.add_argument("--name",choices=tuple(MODES),default="held")
    parser.add_argument("--clean",action="store_true")
    parser.add_argument("--control-sha")
    args = parser.parse_args()
    if not args.run:
        print(json.dumps(dict(udp_executed=False,host=udp.HOST,frames=N,hz=1./STEP)))
    else:
        raw = sys.stdin.buffer.read(65537).strip()
        require(len(raw)<65536 and sha256(raw).hexdigest()==args.control_sha,"control_seal")
        data, outcome = run(args.name, "clean" if args.clean else "burst",json.loads(raw),allow_udp=True)
        packed = json.dumps(data,allow_nan=False,sort_keys=True,separators=(",",":"))
        print(packed)
        print("CHECK",json.dumps(outcome,sort_keys=True),sha256(packed.encode()).hexdigest())
