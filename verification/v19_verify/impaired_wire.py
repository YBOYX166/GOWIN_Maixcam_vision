"""In-memory, receive-only fault trial with the real camera and E99 parser.

After a new series of confirmed surfaces, withhold exactly one datagram per
target exposure at the input of the batch parser. Packets, shared slots, CRC,
sensor clocks, decoder timeouts and frame identities are never rewritten.
This separate worker cannot qualify a camera, a network, a model or a rate.
Only counters, timing, reason strings and identifiers leave the process.
"""
import argparse
from collections import Counter
from contextlib import contextmanager
import ctypes as ct
from hashlib import sha256
from multiprocessing import get_context
from pathlib import Path
import struct
import threading
import time

from dev_roll import np, require, save, version
from geometry_v11.quality import cloud_input as cloud
from geometry_v11.v19 import compact, osr3_live
from inject_recovery import marker
import first_release

MASK = (1 << 32) - 1
SIZES = (1, 2, 3, 5)
STABLE = ("live", "facets")
STRIDE = compact.mi.STRIDE
ORDINAL = 256
MAX_TRIALS = 32


def plan_word(order, first, count):
    require(1 <= order <= MAX_TRIALS and 0 <= first <= MASK and count in SIZES, "plan bounds")
    return (order << 40) | (count << 32) | first


class BatchFilter:
    """A single isolated publisher. Pass slices of its IOCP batch unmodified."""
    def __init__(self, rx, command):
        self.rx, self.command, self.accept = rx, command, rx.accept
        self.word = self.checked = -1
        self.armed, self.log = {}, []

    def __call__(self, n):
        rx = self.rx
        require(0 < n <= compact.mi.BATCH, "bad native batch length")
        if self.checked != rx.dec.validated:
            self.checked = rx.dec.validated
            word = self.command.value
            if word != self.word:
                first, count, order = word & MASK, (word >> 32) & 255, word >> 40
                if word:
                    require(word == plan_word(order, first, count), "corrupt plan")
                self.word = word
                self.armed = {(first+k) & MASK: order for k in range(count)}
        if not self.armed:
            return self.accept(n)
        raw, address = rx.raw, rx.address
        selected = []
        for k in range(n):
            p = k*STRIDE
            if struct.unpack_from(">H", raw, p+24)[0] != ORDINAL:
                continue
            _, size, peer = compact.mi.HEADER.unpack_from(raw, p)
            if peer != 1 or size != rx.dec.length:
                continue
            magic, seq, i, total, w, h, cal, epoch, skew, crc, *tail = compact.wire.HEAD.unpack_from(raw, p+16)
            if (seq not in self.armed or (magic,total,w,h,cal,epoch) != rx.dec.common
                    or abs(skew)>1 or crc or tuple(tail) != rx.dec.tail[0]):
                continue
            self.log.append((self.armed.pop(seq), int(seq), int(i)))
            selected.append(k)
        if not selected:
            return self.accept(n)
        start = 0
        view = memoryview(raw).cast("B")
        try:
            for end in selected+[n]:
                if end > start:
                    rx.raw, rx.address = view[start*STRIDE:end*STRIDE], address+start*STRIDE
                    self.accept(end-start)
                start = end+1
        finally:
            rx.raw, rx.address = raw, address


def collect(link, memory, stop, spec, grid, mode, command):
    """Use production admission and recovery. Deliberately different startup tag."""
    try:
        key = sha256(grid).hexdigest()
        proof = osr3_live.versions("iocp", mode)
        if mode == "OSR3":
            rx = osr3_live.publisher(spec, grid, key, "iocp")
        else:
            require(mode == "OSR2", "unsupported mode")
            rx = compact.publisher(spec, grid, key, "iocp", mode)
        require(type(rx).accept is compact.Publisher.accept and rx.mode == "iocp",
                "unexpected IOCP path")
        tap = BatchFilter(rx, command)
        rx.accept = tap
        rx.delivery = cloud.Delivery(memory, link)
        rebinds = cloud.old.pump(rx, stop, cloud.old.bound_socket,
                                 lambda: link.send(("omission_only", key, proof)))
        require(rx.dec.validated == rx.delivery.total and proof == osr3_live.versions("iocp", mode),
                "delivery or receiver changed")
        details = dict(rx.details(), relay=rx.delivery.detail(), rebinds=rebinds, omitted_here=tap.log,
                       max_lag_ms=rx.max_delay*1000., kernel_loss_known=rx.epochs == 0)
        link.send(("end", dict(rx.dec.counts), rx.dec.validated, rx.high_water, details, rx.failure, {}))
        # The view can acknowledge the final copied slots before the end marker.
        while link.poll(2.):
            if link.recv() == "done":
                break
    except (EOFError, BrokenPipeError):
        pass
    except Exception as exc:
        try:
            link.send(("error", type(exc).__name__, getattr(exc, "winerror", None)))
        except (EOFError, BrokenPipeError, OSError):
            pass
    finally:
        link.close()


@contextmanager
def impaired(geom, grid, mode, campaign, ctx):
    require(mode in ("OSR2", "OSR3") and isinstance(geom.wire, cloud.CloudWire)
            and geom.wire.epoch == 99, "explicit E99 only")
    proof = osr3_live.versions("iocp", mode)
    memory = ctx.RawArray("B", cloud.LENGTH)
    link, writer = ctx.Pipe()
    stop = ctx.Event()
    view = cloud.View(geom, memory)
    view.on_frame = lambda frame: campaign.receipt(view.gen, frame)
    proc = ctx.Process(target=collect, args=(writer, memory, stop, geom.wire, grid, mode,
                                             campaign.command), daemon=True)
    bridge = threading.Thread(target=view.receive, args=(link,), daemon=True)
    try:
        proc.start()
        writer.close()
        require(link.poll(25.) and link.recv() == ("omission_only",sha256(grid).hexdigest(),proof),
                "impaired reader init")
        bridge.start()
        yield view
    finally:
        stop.set()
        writer.close()
        if proc.pid is not None:
            proc.join(5.)
            if proc.is_alive():
                proc.terminate()
                proc.join(3.)
                view.failure = view.failure or "reader stop timeout"
            if not proc.is_alive():
                proc.close()
        if bridge.ident is not None:
            bridge.join(3.)
        link.close()
        ct.memset(ct.addressof(memory), 0, cloud.LENGTH)
        require(not bridge.is_alive(), "reader thread stuck")


def delta(seq, start):
    return ((seq-start+(1<<31)) & MASK) - (1<<31)


class Campaign:
    def __init__(self, command, sizes, spacing, *, require_origin=False):
        self.provenance = first_release.FirstRelease() if require_origin else None
        require(1 <= len(sizes) <= MAX_TRIALS and all(n in SIZES for n in sizes), "bad sizes")
        require(4 <= spacing <= 80, "spacing")
        self.command, self.sizes, self.spacing = command, tuple(sizes), spacing
        self.frames, self.decisions, self.events = {}, {}, []
        self.states = Counter()
        self.last, self.streak, self.active = None, 0, None
        self.done = threading.Event()

    def receipt(self, gen, frame):
        i = int(frame["frame_id"])
        require(i not in self.frames, "repeated admission")
        self.frames[i] = (int(gen), float(frame["seconds"]), int(frame["certificate"]["tick"]))
        if self.provenance is not None:
            self.provenance.receive(int(gen),frame)

    def observe(self, gen, ring, meta):
        require(meta["live"] and meta["origin"] == "hardware" and meta["rx_generation"] == gen,
                "unbound input")
        frame = ring[-1]
        state = marker(meta["solid"], frame)
        now = time.perf_counter()
        if self.provenance is not None:
            self.provenance.observe(int(gen),frame,meta["solid"])
        self.record(int(gen), int(frame["frame_id"]), state, now)

    def record(self, gen, i, state, when):
        require(i not in self.decisions, "reused analysis")
        self.decisions[i] = (gen, when, state)
        self.states[state] += 1
        if self.done.is_set():
            return
        previous, self.last = self.last, (gen, (i+1)&MASK, state)
        self.streak = self.streak+1 if previous == (gen,i,state) else 1
        if self.active is not None:
            row = self.active
            end = (row["first"]+row["size"]) & MASK
            if delta(i,end) < 0:
                return
            if state == row["kind"] or state == "live" or delta(i,end) >= 126:
                row["stop"] = i
                self.active, self.streak = None, 0
                if len(self.events) == len(self.sizes):
                    self.done.set()
            return
        if state not in STABLE or self.streak < self.spacing:
            return
        order = len(self.events)+1
        start, size = (i+5)&MASK, self.sizes[order-1]
        self.active = dict(order=order, armed=i, generation=gen, first=start,
                           size=size, kind=state)
        self.events.append(self.active)
        self.command.value = plan_word(order, start, size)

    def score(self, log):
        """Score after joining both workers. Never drop a failed or interrupted attempt."""
        from geometry_v11.studio.cadence import interval

        # No new segment can publish even an open surface before eight
        # complete inputs and two independent later challengers.
        firsts, admitted = {}, Counter()
        for i, (g, _, _) in self.frames.items():
            a = firsts.setdefault(g, i)
            admitted[g] += 1
            if i in self.decisions:
                generation, _, state = self.decisions[i]
                require(generation == g, "cross-generation decision")
                if state in STABLE:
                    require(delta(i, a) >= 9 and admitted[g] >= 10, "early publication")
        require(self.decisions.keys() <= self.frames.keys(), "orphaned analysis")
        require(all(o in range(1,len(self.events)+1) and k == ORDINAL for o, _, k in log),
                "unknown omission")
        rows = []
        for event in self.events:
            record = dict(event, impaired=False, isolated=False, recovered=False)
            rows.append(record)
            n, first = event["size"], event["first"]
            dropped = [seq for o, seq, _ in log if o == event["order"]]
            expected = [(first+j)&MASK for j in range(n)]
            record["dropped"] = dropped
            require(len(dropped) == len(set(dropped)) and set(dropped) <= set(expected),
                    "incorrect omission")
            if set(dropped) != set(expected):
                record["status"] = "incomplete_injection"
                continue
            record["impaired"] = True
            if not self.frames.keys().isdisjoint(expected):
                record["status"] = "redundant_input"
                continue
            before, start = (first-1)&MASK, (first+n)&MASK
            if start not in self.frames or before not in self.frames:
                record["status"] = "overlap_with_other_loss"
                continue
            # A previously good run can already have ended while the filter
            # was arming. Require the same generation and adjacent ticks
            # throughout the untreated prefix, including wrap at uint32.
            prefix = [(event["armed"]+j)&MASK for j in range(5)]
            require((prefix[-1]+1)&MASK == first, "arming offset")
            # An injection need not have *caused* a loss of the current
            # result. Do not exclude a missing or already invalid prefix
            # from the trial denominator; label it independently.
            prefix_states = [self.decisions[k][2] if k in self.decisions else None
                             for k in prefix]
            record["precondition"] = ("preexisting_withdrawal" if any(
                t is not None and t != event["kind"] for t in prefix_states)
                else "unobserved" if None in prefix_states else "model_intact")
            if not all(k in self.frames and self.frames[k][0] == event["generation"]
                       for k in prefix) or not all(
                    self.frames[a][1] < self.frames[b][1] and
                    interval((self.frames[b][2]-self.frames[a][2])&0xffffffffffffffff, 1, 42)
                    for a,b in zip(prefix,prefix[1:])):
                record["status"] = "interrupted_while_arming"
                continue
            gen, t0, stamp = self.frames[start]
            old, tb, prior = self.frames[before]
            require(old != gen, "resumed without withdrawal")
            record.update(new_gen=gen, first_new=start)
            if not (old == event["generation"] and firsts[gen] == start and tb < t0 and
                    interval((stamp-prior)&0xffffffffffffffff, n+1, 42)):
                record["status"] = "overlap_with_other_reset"
                continue
            if "stop" not in event:
                record["status"] = "interrupted_at_end"
                continue
            last = event["stop"]
            count = delta(last,start)+1
            require(1 <= count <= 1000, "ambiguous stop")
            ids = [(start+j)&MASK for j in range(count)]
            if not all(k in self.frames and self.frames[k][0] == gen and
                       interval((self.frames[k][2]-self.frames[k-1 if k else MASK][2])
                                &0xffffffffffffffff, 1, 42) for k in ids[1:]):
                record["status"] = "interrupted_during_acquisition"
                continue
            votes = [(j+1,self.decisions[k][2]) for j,k in enumerate(ids) if k in self.decisions]
            if not all(self.frames[a][1]<self.frames[b][1] for a,b in zip(ids,ids[1:])):
                record["status"] = "non_increasing_receive_clock"
                continue
            record.update(isolated=True, skipped=count-len(votes), fresh_inputs=count,
                          distinct_states=dict(Counter(t for _,t in votes)))
            _, t, state = self.decisions[last]
            if state == event["kind"] or state == "live":
                require(t >= t0 and count >= 10 and votes[-1][0]==count, "bad recovery time")
                if self.provenance is not None:
                    record["origin"] = self.provenance.verify(gen,state,start,last)
                record.update(status="confirmed", recovered=True, result=state,
                              first_rx_to_decision_ms=round((t-t0)*1000.,3),
                              previous_rx_to_decision_ms=round((t-tb)*1000.,3))
            else:
                record["status"] = "timeout"
        summary = {}
        for kind in STABLE:
            subset = [r for r in rows if r["kind"] == kind]
            if not subset:
                continue
            times = [r["first_rx_to_decision_ms"] for r in subset if r["recovered"]]
            intact = [r for r in subset if r["isolated"] and r.get("precondition")=="model_intact"]
            clean = [r["first_rx_to_decision_ms"] for r in intact if r["recovered"]]
            summary[kind] = dict(total=len(subset), isolated=sum(r["isolated"] for r in subset),
                                 prefix=dict(Counter(r.get("precondition","not_checked") for r in subset)),
                                 intact_isolated=len(intact), intact_recovered=len(clean),
                                 intact_within_500ms=sum(x<=500. for x in clean),
                                 intact_p50_p95_max_ms=np.round(np.percentile(clean,[50,95,100]),3).tolist()
                                 if clean else None,
                                 recovered=len(times), within_500ms=sum(x <= 500. for x in times),
                                 p50_p95_max_ms=np.round(np.percentile(times,[50,95,100]),3).tolist()
                                 if times else None)
        return dict(plan=self.sizes, spacing=self.spacing, completed=self.done.is_set(),
                    receipts=len(self.frames), decisions=len(self.decisions), states=dict(self.states),
                    trials=rows, summary=summary)


def exercise(proof, sizes, repeats, spacing, limit):
    from selection import data, current_trial
    from prove_live import session
    from geometry_v11.studio import cadence, stream
    from geometry_v11.v19 import cold_extra, burst_fast
    import inject_recovery
    require(8 <= limit <= 240 and 1 <= repeats <= 8, "trial budget")
    current_trial(data(proof))
    binding, geom, grid = session(proof)
    mode = binding["transport"]
    require(cadence.speed(geom)==42 and mode in ("OSR2","OSR3"), "unsupported timing")
    def sources():
        return version(Path(__file__),Path(inject_recovery.__file__),Path(first_release.__file__))
    fast_burst = burst_fast.connect()
    start = sources()
    ctx = get_context("spawn")
    campaign = Campaign(ctx.Value("Q",0), tuple(sizes)*repeats, spacing, require_origin=True)
    with impaired(geom, grid, mode, campaign, ctx) as view:
        service = stream.Stream(view, geom, campaign.observe, automatic=True, chart=True,
                                registration_grid=grid, refinement="refine", split_surface=True)
        campaign.provenance.auto = service.auto
        with service:
            until = time.perf_counter()+limit
            while not campaign.done.wait(.04) and time.perf_counter() < until:
                require(not view.closed and not service.fault and service.worker.is_alive(),
                        "impaired service stopped")
            require(not view.closed and not service.fault, "trial interrupted")
        report = service.auto.report()
    current_trial(data(proof))
    require(start == sources(), "diagnostic source changed")
    require(not view.failure, "receiver failure " + str(view.failure)[:90])
    require(view.closed and not service.fault, "station close " + str(service.fault)[:90])
    info = view._details
    result = campaign.score(info["omitted_here"])
    print(mode,"receive-only omission",result["summary"],"complete",result["completed"])
    print("status",dict(Counter(r["status"] for r in result["trials"])))
    fast = cold_extra.connect()
    save("impaired_wire",dict(type="intentional_preassembly_omission", proof=proof, transport=mode,
         receiver=binding["receive_proof"], sources=start, ordinal=ORDINAL, numeric_only=True,
         injection_site="host_IOCP_before_assembly", simulated_hardware=False, real_camera=True, natural=False,
         qualifies_rate=False, metric_accuracy=False, release_check="8+2/v1", decoder=dict(view.dec.counts),
         rebinds=info["rebinds"], relay_omitted=info["relay"]["omitted"],
         burst=fast_burst.digest if fast_burst is not None else None,
         cold=fast.digest if fast is not None else None, change=report.get("change_kernel_sha256"),
         pose=report.get("pose_kernel_sha256"), counts=report["counts"], routes=report["routes"],
         stages_ms=report["stages_ms"], **result))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("proof")
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--sizes", nargs="+", type=int, choices=SIZES, default=SIZES)
    p.add_argument("--spacing", type=int, default=12)
    p.add_argument("--limit", type=int, default=60)
    exercise(**vars(p.parse_args()))
