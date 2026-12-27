"""Windows loopback, synthetic optical inputs, no physical board, screen or camera.

Negotiated mode for this experiment: one 24 ms LIVE frame, plus up to 192
datagrams of replay, per period. The reference sender uses only 127.0.0.1.
No queued raw images are persisted. Failure and stall windows are counted.
"""
from dataclasses import replace
import json
from multiprocessing import get_context
import socket
import sys
import time

from fixture import ROOT, TEST, packets, pack, np, w

sys.path.insert(0, str(ROOT/"verification/v20_verify/geometry"))

HOST = "127.0.0.1"
PERIOD = .024
EXTRA = 192
BURST = 8
TICKS = 648000


class Template:
    """Amortize packing without caching timestamps, sequence numbers or checksums."""
    def __init__(self, src):
        self.data = memoryview(bytearray(b"".join(packets(src))))
        if len(self.data) != w.LENGTH*w.LIVE:
            raise ValueError("LIVE packet count")
        def column(fmt, off):
            return np.ndarray((w.LIVE,), fmt, buffer=self.data, offset=off, strides=(w.LENGTH,))
        self.seq, self.tick, self.sums = column(">u4", 4), column(">u8", 24), column(">u4", w.LENGTH-4)
        self.bodies = [self.data[i:i+w.LENGTH-4] for i in range(0, len(self.data), w.LENGTH)]

    def groups(self, serial, replay, pos, quota):
        self.seq[:] = serial
        self.tick[:] = serial*TICKS
        # Spread work across a period to avoid one giant burst. Exactly
        # 24 groups of (3 x 25) LIVE interleaved with <=8 STILL packets.
        for i in range(0, w.LIVE, 25):
            j = i+25
            self.sums[i:j] = [w.crc32(b) for b in self.bodies[i:j]]
            body = self.data[i*w.LENGTH:j*w.LENGTH]
            if quota and j % 75 == 0:
                cnt = min(8, quota)
                yield bytes(body) + replay[pos*w.LENGTH:(pos+cnt)*w.LENGTH]
                pos += cnt
                quota -= cnt
            else:
                yield body


def source(conn, destination, periods):
    """Send independent rendered stills, then loop their payloads to exercise the link."""
    import hd_scene as sim
    sim.cv2.setNumThreads(1)
    test = list(sim.matrix(True))[1]
    live, queue = [], bytearray()
    camera = sim.camera("hd_crop")
    for k, f in enumerate(sim.frames(test, camera)):
        live.append(Template(pack(f, False)))
        queue.extend(b''.join(packets(pack(f, True), seq=k+1)))
    other = replace(test, form="empty", material="empty", seed=test.seed+8000)
    removed = Template(pack(next(iter(sim.frames(other, camera))), False))
    sender(conn, destination, periods, camera, [(0, live, queue, live)], removed)


def sender(conn, destination, periods, camera, groups, removed):
    """groups = (first exposure - 1, capture templates, replay bytes, later LIVE)."""
    if not groups or groups[0][0]<0 or periods <= groups[-1][0]+218:
        raise ValueError("replay outside test")
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as tx:
        tx.bind((HOST, 0))
        peer = (HOST, destination)
        tx.connect(peer)
        # Windows SDK ws2ipdef.h, UDP_SEND_MSG_SIZE. Only this localhost
        # sender batches its system calls. The IOCP side gets single packets.
        tx.setsockopt(socket.IPPROTO_UDP, 2, w.LENGTH)
        conn.send((tx.getsockname()[1], camera))
        if conn.recv() != "start":
            return
        pos = 0
        still_count = 0
        selected = -1
        start = time.perf_counter()+.05
        worst = 0.
        for k in range(periods):
            serial = k+1
            if selected+1 < len(groups) and k==groups[selected+1][0]:
                if selected>=0 and pos!=len(queue)//w.LENGTH:
                    raise RuntimeError("overlapping replay")
                selected += 1
                pos = 0
            first, live, queue, later = groups[max(0,selected)]
            elapsed = k-first
            if k >= periods-10:
                batch = removed
            elif 0 <= elapsed < BURST:
                batch = live[elapsed]
            else:
                batch = later[(elapsed-BURST) % len(later)]
            quota = min(EXTRA, len(queue)//w.LENGTH-pos) if elapsed >= BURST else 0
            target = start+PERIOD*k
            n = 0
            for body in batch.groups(serial, queue, pos, quota):
                due = target + n*PERIOD/(w.LIVE+quota)
                while time.perf_counter() < due:
                    pass
                if tx.send(body) != len(body):
                    raise RuntimeError("short local write")
                n += len(body)//w.LENGTH
            if n != w.LIVE + quota:
                raise AssertionError("quota")
            pos += quota
            still_count += quota
            worst = max(worst, time.perf_counter() - target - PERIOD)
        conn.send(dict(still_sent=still_count, late_ms=round(worst*1e3, 2),
                       start=start, source_seconds=time.perf_counter()-start))


def run(periods=500, *, transmitter=source, config=(), solver="original", monitor=None):
    if not 250 <= periods <= 2500:
        raise ValueError("6 to 60s test")
    import cv2
    from geometry_v11 import queued_reader as qr
    from geometry_v11.v20 import link
    from geometry_v11.v20 import wire_native as fast
    cv2.setNumThreads(1)
    ctx = get_context("spawn")
    qr.build("iocp")
    fast.build()
    lib = qr.library("iocp")
    summary = dict(scope="synthetic_windows_loopback_no_screen_no_camera", periods=periods,
                   live_templates=8, period_ms=24, replay_quota=EXTRA)
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 16*1024*1024)
        sock.bind((HOST, 0))
        parent, child = ctx.Pipe()
        process = ctx.Process(target=transmitter,
                              args=(child, sock.getsockname()[1], periods, *config))
        process.start()
        child.close()
        if not parent.poll(70):
            raise TimeoutError("renderer")
        port, camera = parent.recv()
        binding = replace(TEST, peer=(HOST, port))
        session = qr.Session(lib, "iocp", sock, binding.peer)
        dec = link.Duplex(binding)
        station = link.Station(binding, camera, calibrated_id=TEST.calib_id, solver=solver)
        raster = fast.Raster()
        buf = fast.Buffer()
        start = time.perf_counter()
        parent.send("start")
        stamp, receipt, progress, observed = [], [], [], set()
        model_seen = None
        source_result = None
        durations = []
        try:
            while time.perf_counter()-start < periods*PERIOD*4+15.:
                n = session.read(buf)
                if n < 0:
                    raise OSError("IOCP", -n)
                now = time.perf_counter()
                for frame in dec.batch(buf, n):
                    mark = station.accept(frame)
                    if station.result is not None and model_seen is None:
                        model = station.result
                        model_seen = dict(first=model.first, last=model.last,
                                          ms=round(model.processing_ms, 2),
                                          reason=model.audit.get("reason"),
                                          dimensions=None if not model.box else list(model.box["dims"]))
                    if not mark:
                        continue
                    # Real CPU work. Produce a display texture from trusted
                    # native Q6 each time. No monitor refresh is inferred.
                    rgb = raster.draw(frame)
                    if rgb.shape != (720, 1280, 4):
                        raise AssertionError("bad raster")
                    sent = time.perf_counter()
                    if monitor is not None:
                        monitor(station, frame, mark, sent)
                    stamp.append(frame.seq)
                    observed.add(frame.crc)
                    receipt.append(sent)
                    progress.append((frame.seq, mark["compatible"]))
                    durations.append((sent-frame.complete_s)*1000.)
                if not n:
                    dec.expire(now)
                    station.expire(now)
                if source_result is None and parent.poll():
                    source_result = parent.recv()
                    finish = time.perf_counter()
                if source_result is not None and (stamp and stamp[-1]==periods or now-finish>.4):
                    break
        finally:
            high = session.close()
            process.join(3)
            if process.is_alive():
                process.terminate()
                process.join(2)
            station.close()
        if process.exitcode != 0 or source_result is None:
            raise RuntimeError(("sender did not complete", len(stamp), dec.live.counts))
        if len(stamp) < 2:
            raise RuntimeError(str((source_result, dec.live.counts, dec.still.counts)))
        if monitor is not None:
            summary["monitor"] = monitor.report()
        # A sliding 1s or 5s wall-clock window ending immediately before
        # any arrival, plus the end of our observed interval.
        stamps = np.asarray(receipt)
        low = {}
        for window in (1, 5, 10):
            end = stamps[stamps>=stamps[0]+window]
            low[str(window)] = (int(np.min(np.searchsorted(stamps, end) -
                                           np.searchsorted(stamps, end-window))) if len(end) else None)
        summary.update(source=source_result, live=dict(dec.live.counts), still=dict(dec.still.counts),
                       join=dict(station.collect.counts), station=dict(station.counts),
                       model=model_seen, receiver_peak=high, input_patterns=len(observed),
                       missing=periods-len(stamp), last_frame=stamp[-1],
                       first_complete_ms=round((stamps[0]-start)*1e3, 2),
                       delivered_fps=round((len(stamp)-1)/(stamps[-1]-stamps[0]), 3),
                       target_fps=round(1./PERIOD, 3),
                       opening_sequence=stamp[0], consecutive=stamp==list(range(1,periods+1)),
                       solver=solver,
                       frame_gap_ms=np.round(np.percentile(np.diff(stamps)*1e3,
                                                           [50,95,99,100]),3).tolist(),
                       measured_wall_fps=round(len(stamp)/max(
                           source_result['source_seconds'], stamps[-1]-source_result["start"]), 3),
                       last_completion_ms=round((stamps[-1]-source_result['start'] -
                                                source_result['source_seconds'])*1000, 2),
                       window_count_min=low,
                       held_after_removal=sum(ok for k, ok in progress if k > periods-10),
                       endpoint_to_texture_ms=np.round(np.percentile(durations, [50, 95, 99, 100]), 2).tolist())
    return summary


if __name__ == "__main__":
    from datetime import datetime
    from multiprocessing import freeze_support
    freeze_support()
    result = run(int(sys.argv[1]) if len(sys.argv)>1 else 500)
    dest = ROOT / ".sim_out" / "v20" / ("loop_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f")+".json")
    with dest.open("x", encoding="utf8") as out:
        print(json.dumps(result, sort_keys=True, allow_nan=False), file=out)
    print(dest.name, json.dumps(result))
