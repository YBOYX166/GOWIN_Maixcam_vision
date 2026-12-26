"""Synthetic 42 Hz integration stress. No camera, network, private samples, renderer or live API.

Two-view ray intersections and independent noise supply new samples. The
station never learns the dimensions, schedule, depth or expected decisions.
Only the final test compares against the schedule and shape. The test double
can neither serve frames nor be selected by the production station.
"""
import argparse
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
import time
from types import SimpleNamespace

from dev_roll import save, np, require, summary
import test_auto_v19 as rays
from test_compact import new, encode, w
from geometry_v11.quality import cloud_input, cloud_profile
from geometry_v11 import support_profile
from geometry_v10 import metric_input_v10 as mi
from geometry_v11.v19.throughput import Profile
from geometry_v11.studio.stream import Stream
from geometry_v11.area_worker import Binding

TICK = 642512
PERIOD = TICK/27000000.
SCHEDULE = (("place",133), ("translate",10), ("away",127), ("cover",15),
            ("remove",42), ("return",130), ("bad_eye",12), ("remove",22))


def generated_records(engine, schedule, workers):
    """Prepare only synthetic inputs. Lossless local RAM cache, never persisted."""
    try:
        import lz4.block as codec
    except ImportError:
        codec = None

    def one(spec):
        block = engine.make(*spec)
        return codec.compress(memoryview(block).cast("B")) if codec else block

    def specs():
        displacement_step = 0
        for i, phase in enumerate(schedule, 1):
            displacement_step = displacement_step + 1 if phase == "translate" else 0
            yield i, phase, displacement_step

    with ThreadPoolExecutor(workers, thread_name_prefix="ray") as pool:
        queue = deque(pool.map(one, specs()))
    cached = sum(len(r) if codec else r.nbytes for r in queue)
    print("Prepared",len(queue),"generated packet sets in RAM",round(cached/2**20,1),"MiB",flush=True)

    def dequeue():
        while queue:
            raw = queue.popleft()
            if codec:
                data = codec.decompress(raw,return_bytearray=True)
                yield np.frombuffer(data,"u1").reshape(-1,mi.STRIDE)
            else:
                yield raw
    return dequeue()


class TestPanel(Stream):
    def __init__(self, *args, **kwargs):
        self.decisions = {}
        super().__init__(*args, **kwargs)

    def publish(self, value):
        if value is None:
            return
        _, f, m = value
        i = f["frame_id"]
        s = m["solid"]
        require(i not in self.decisions, "trial repeated a frame")
        if s["state"] == "live":
            require(s["frame"] == i and s["crc"] == f["crc32"] and s["initial"] != i
                    and s["support"] >= 2 and s["box"]["fresh"], "model lineage")
            dims = list(s["box"]["dims"])
        else:
            require("box" not in s, "prior box retained")
            dims = None
        self.decisions[i] = (time.perf_counter(), s["state"], dims, s.get("reason", ""))

    def head(self, *args, **kwargs):
        raise AssertionError("synthetic output cannot be served")


class Fixture:
    def __init__(self, scene, mode):
        wire = cloud_profile.CloudWire(calib_id=0x74657374, epoch=99,
                                      constants=cloud_profile.coefficients(scene.cam))
        self.geom = Binding(SimpleNamespace(wire=wire, cam=scene.cam))
        self.geom.wire = wire
        self.geom.capture_class = 42
        self.mode = mode
        # Opposite principal-point offsets of one full raw pixel per eye.
        # Keep the production guard that rejects identity/row-only grids.
        self.grid = rays.grid(left=16, right=-16)
        if mode == "OSR3":
            from test_osr3_input import new as new3
            self.rx = new3(self.geom, self.grid)
        else:
            self.rx = new(self.geom, self.grid, mode)
        self.view = cloud_input.View(self.geom, self.rx.delivery.memory)
        self.link = self.rx.delivery.link
        self.left = scene.render()
        self.right = scene.render(offset_px=22)
        self.negative = scene.empty
        self.moving = [scene.render(offset_px=k*2) for k in range(1, 11)]

    def make(self, i, phase, displacement_step=0):
        render, issue = self.left, None
        if phase == "away":
            render = self.right
        elif phase == "remove":
            render = self.negative
        elif phase == "cover":
            render, issue = self.right, "occlusion"
        elif phase == "translate":
            require(1<=displacement_step<=len(self.moving),"nonmonotone path")
            render = self.moving[displacement_step-1]
        elif phase == "bad_eye":
            issue = "right"
        sample = rays.sample(render, i, issue)
        raw = np.frombuffer(sample, w.DTYPE).reshape(480,640).copy()
        for eye,shift in (("left",1),("right",-1)):
            raw["raw_"+eye] = np.roll(raw[eye],shift,axis=1)
            raw["raw_"+eye][:,0 if shift>0 else -1] = 0
            if shift>0:
                raw[eye][:,-2:] = 0
            else:
                raw[eye][:,:1] = 0
            raw[eye][-1,:] = 0
        # The geometric ray generator deliberately has no sensor-specific
        # flags. Compute the E98 bit at the wire boundary, before producing
        # the CRC and the XYZ slots. Do not change a received observation.
        raw["conf"] &= 254
        raw["conf"] |= support_profile.reference(raw["disp_q"], raw["conf"]).astype("u1")
        base = "OSR2" if self.mode == "OSR3" else self.mode
        pack, blob, xyz = encode(raw, self.grid, i, TICK*i, self.geom, only=base)
        # Prepare the native socket records BEFORE the timed phase. Lighting
        # simulation and NumPy reference point generation are not camera work.
        data = pack[base]
        if self.mode == "OSR3":
            from osr3_fixture import datagrams
            data = datagrams(blob,xyz,data[-1][32:96],i,self.geom.wire)
        length = len(data[0])
        block = np.zeros((len(data), mi.STRIDE), "u1")
        block[:,8:16].view("<u4")[:] = length, 1
        block[:,16:16+length] = (data if self.mode == "OSR3" else
                                 np.frombuffer(b"".join(data), "u1").reshape(len(data),length))
        return block

    def send(self, packets):
        rx = self.rx
        view = self.view
        total = len(packets)
        # Deterministic preceding offsets. Use real motion/CPU clocks for the
        # last packet and every decision. This is not a link-rate benchmark.
        epoch = time.perf_counter()
        packets[:,:8].view("<f8")[:,0] = epoch+np.arange(1-total,1)*(.015/total)
        for j in range(0, total, mi.BATCH):
            group = packets[j:j+mi.BATCH]
            rx.raw[:group.nbytes] = memoryview(group).cast("B")
            rx.accept(len(group))
        while self.link.data:
            event = self.link.data.popleft()
            if event[0] == "reset":
                with view.lock:
                    view.change((event[1],event[2]))
            else:
                view.ingest_frame(event,self.link)
        return epoch


def trial(mode="OSR2", refine="refine", z=1220., work=2):
    require(1 <= work <= 5, "trial bounds")
    scene = rays.Scene(z=z)
    engine = Fixture(scene, mode)
    schedule = []
    for phase, count in SCHEDULE:
        schedule.extend([phase]*count)
    order = list(enumerate(schedule, start=1))
    events = {}
    profile = Profile()
    records = generated_records(engine, schedule, work)
    profile.begin = time.perf_counter()
    with TestPanel(engine.view, engine.geom, automatic=True, chart=True, diagnostics=True,
                   registration_grid=engine.grid, refinement=refine, profiler=profile) as pipe:
        start = time.perf_counter()+.02
        for (i,phase),entries in zip(order,records,strict=True):
            due = start+(i-1)*PERIOD
            if due > time.perf_counter():
                time.sleep(max(0., due-time.perf_counter()))
            require(not pipe.fault, pipe.fault)
            events[i] = engine.send(entries)
            if i == 2:
                require(engine.view.dec.validated==2,
                        "fixture rejected "+str(engine.rx.dec.counts))
        time.sleep(.04)
        profile.end = time.perf_counter()
    require(not pipe.fault and engine.view.dec.validated == len(order) and
            engine.rx.delivery.relay_loss == 0, "not all exposures validated")
    observations = pipe.decisions
    stages = {}
    for phase in sorted(set(schedule)):
        ids = [i for i,name in order if phase==name]
        rows = [observations[i] for i in ids if i in observations]
        dims = [r[2] for r in rows if r[2] is not None]
        stages[phase] = dict(exposures=len(ids), checked=len(rows), models=len(dims),
                            reasons=dict(Counter(r[-1] for r in rows if r[-1])),
                            states=dict(Counter(r[1] for r in rows)))
        if dims:
            stages[phase]["abs_pct_p50_p95"]=np.round(np.percentile(
                np.abs(np.asarray(dims)/scene.dims-1)*100, [50,95], axis=0),4).tolist()
    only_static = {"place","return","away"}
    unsafe = sum(v["models"] for k,v in stages.items() if k not in only_static)
    onset = []
    for i,phase in order:
        if phase not in only_static or (i>1 and schedule[i-2]==phase):
            continue
        emitted = next((j for j in range(i,min(i+120, len(order)+1)) if schedule[j-1]==phase
                        and j in observations and observations[j][2] is not None),None)
        onset.append(None if emitted is None else round(1000.*(observations[emitted][0]-events[i]),3))
    result = dict(type="synthetic_timed_station", mode=mode, board=False, photos=False,
                  latency_ms=onset, profile=profile.report(), stages=stages, solver=pipe.auto.report(),
                  unverified_exposures=len(order)-len(observations), false_models=unsafe,
                  generated_input_delay_ms=summary([(events[i]-start-(i-1)*PERIOD)*1000 for i in events]),
                  synthetic_hz=(len(events)-1)/(events[len(events)]-events[1]),
                  firmware_calibration=False, refinement=refine)
    save("integration",result)
    print("Synthetic", mode, len(events), "analysed",len(observations), "response", onset,
          "false", unsafe, "hz",round(result["synthetic_hz"],2),
          "generator delay",result["generated_input_delay_ms"])
    for k,v in stages.items():
        print(k,v["models"],"/",v["exposures"], v.get("abs_pct_p50_p95",[]), v["reasons"])
    require(unsafe == 0 and all(a is not None for a in onset), "response or negative control")


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--mode",choices=("OSR1","OSR2","OSR3","OSC9"),default="OSR2")
    p.add_argument("--refine",choices=("seed","six","refine"),default="refine")
    p.add_argument("--z",type=float,default=1220.)
    p.add_argument("--work",type=int,default=2)
    trial(**vars(p.parse_args()))
