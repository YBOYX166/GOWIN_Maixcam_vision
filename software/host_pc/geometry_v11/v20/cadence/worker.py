"""Run the existing HD solver behind a single 8-exposure shared mailbox.

Frame eligibility, CRC comparison, publication, current-view proof,
turn sequence and expiry remain owned by link.Station. No untrusted RPC:
the duplex pipe and anonymous mapping are inherited by one spawned child.
"""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from multiprocessing import get_context
from time import perf_counter, process_time
import traceback

import numpy as np
from .. import link, wire as w
from . import merge

SHAPE = (8, w.HEIGHT, w.WIDTH)
CAPACITY = 8*w.COUNT*w.DTYPE.itemsize


def _view(buffer):
    return np.frombuffer(buffer, w.DTYPE).reshape(SHAPE)


def _restore(stamps, pixels):
    if len(stamps) != 8:
        raise ValueError("incomplete_shared_burst")
    burst = []
    for meta, a in zip(stamps, pixels, strict=True):
        if (type(meta) is not w.Frame or meta.full or meta.crc != w.crc32(a)
                or a.flags.writeable):
            raise ValueError("shared_snapshot_integrity")
        q, c = a["disp_q"], a["conf"]
        trusted = w.reliable(q, c)
        trusted.flags.writeable = False
        burst.append(replace(meta, pixels=a, q=q, conf=c, trusted=trusted, preview=a["left"]))
    return tuple(burst)


def _worker(pipe, buffer):
    try:
        import cv2
        cv2.setNumThreads(1)
        # Exclude DLL and optimizer loading from the live ingress interval.
        from .. import joint_turns, cascade, hd
        pixels = _view(buffer)
        pixels.flags.writeable = False
        pipe.send(("ready", CAPACITY))
        while True:
            command = pipe.recv()
            if command is None:
                break
            if command[0]=="joint":
                pipe.send(merge.resolve(*command[1:]))
                continue
            stamps, cam, seg, solver = command
            start = perf_counter()
            cpu = process_time()
            burst = _restore(stamps, pixels)
            ready = perf_counter()
            result = link.reconstruct(burst, cam, seg, solver)
            end = perf_counter()
            if not all(meta.crc == w.crc32(img) for meta, img in zip(stamps, pixels, strict=True)):
                raise ValueError("shared_snapshot_changed")
            pipe.send(("ok", result, dict(
                verify_ms=1000.*(ready-start), fit_ms=1000.*(end-ready),
                worker_cpu_ms=1000.*(process_time()-cpu), worker_s=start)))
            del burst,result,stamps,command
    except Exception:
        pipe.send(("error", traceback.format_exc(limit=6)))
    finally:
        pipe.close()


class _Mailbox:
    """The caller never pickles image arrays or blocks on a fit call."""
    def __init__(self):
        ctx = get_context("spawn")
        self._buffer = ctx.RawArray("B", CAPACITY)
        self._views = _view(self._buffer)
        self._pipe, child = ctx.Pipe()
        self._worker = ctx.Process(target=_worker, args=(child,self._buffer), name="OSH4-fit")
        self.history = deque(maxlen=64)
        self._worker.start()
        child.close()
        try:
            reply = self._get(60.)
            if reply != ("ready", CAPACITY):
                raise RuntimeError("solver_startup")
        except BaseException:
            self._stop()
            raise
        self._feed = ThreadPoolExecutor(max_workers=1, thread_name_prefix="OSH4-mailbox")

    def _get(self, timeout):
        if not self._pipe.poll(timeout):
            raise TimeoutError("solver_timeout")
        response = self._pipe.recv()
        if response[0] == "error":
            raise RuntimeError(response[1])
        return response

    def _post(self, burst, cam, seg, solver, submitted):
        started = perf_counter()
        tags = []
        for dst, frame in zip(self._views, burst, strict=True):
            src = frame.pixels
            if (not isinstance(frame, w.Frame) or not frame.full or src.dtype != w.DTYPE or
                    src.shape != SHAPE[1:] or not src.flags.c_contiguous or src.flags.writeable):
                raise ValueError("native_readonly_still_required")
            np.copyto(dst.view("u1"), src.view("u1"), casting="no")
            tags.append(replace(frame, q=None, conf=None, trusted=None, preview=None, pixels=None))
        copied = perf_counter()
        self._pipe.send((tags,cam,seg,solver))
        status, answer, audit = self._get(90.)
        received = perf_counter()
        if (status != "ok" or type(answer) is not link.Measurement or
                (answer.first,answer.last,answer.segment,answer.end_tick) !=
                (tags[0].seq,tags[-1].seq,seg,tags[-1].tick)):
            raise RuntimeError("solver_descriptor")
        self.history.append(dict(audit, first=answer.first, last=answer.last,
                                 submit_s=submitted, received_s=received,
                                 queue_ms=(started-submitted)*1000.,
                                 copy_ms=(copied-started)*1000.,
                                 total_ms=(received-submitted)*1000.))
        return answer

    def submit(self, fn, burst, cam, seg, solver):
        if fn is not link.reconstruct or len(burst) != 8:
            raise ValueError("unexpected_solver_contract")
        return self._feed.submit(self._post, burst, cam, seg, solver, perf_counter())

    def _associate(self,ticket,matrix,cam):
        self._pipe.send(("joint",ticket,matrix,cam))
        return self._get(10.)

    def resolve(self,ticket,matrix,cam):
        return self._feed.submit(self._associate,ticket,matrix,cam)

    def _stop(self):
        try:
            if self._worker.is_alive():
                self._pipe.send(None)
                self._worker.join(3.)
        except (EOFError, BrokenPipeError, OSError):
            pass
        finally:
            self._pipe.close()
            if self._worker.is_alive():
                self._worker.terminate()
            self._worker.join()
            self._worker.close()
            self._views.view("u1").fill(0)
            self._buffer = self._views = None

    def shutdown(self, *, wait, cancel_futures):
        # Never tear down the mapping while a child may read the token.
        self._feed.shutdown(wait=True, cancel_futures=cancel_futures)
        self._stop()


class IsolatedStation(merge.DeferredJoint,link.Station):
    """Same API as Station. Create inside a guarded Windows main entry."""
    def __init__(self, *args, defer_joint=False, **kwargs):
        self._pending=None
        self._arm_fence=None
        self._defer=defer_joint
        self._series=0
        self.last_joint=None
        self.merge_history=deque(maxlen=64)
        super().__init__(*args, **kwargs)
        self.pool.shutdown(wait=True, cancel_futures=True)
        self.pool = _Mailbox()

    @property
    def fit_history(self):
        return tuple(self.pool.history)
