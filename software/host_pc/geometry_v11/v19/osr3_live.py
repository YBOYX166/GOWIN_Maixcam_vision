"""OSR3-only worker sharing E99 validation and bounded slot publication.

All prior proofs retain the original process, entry points, and code hashes.
Explicit dispatch by qualified transport only. No fallback from OSR3.
"""
from contextlib import contextmanager
import ctypes as ct
import hashlib
from multiprocessing import get_context
from pathlib import Path
import threading

from .. import isolated_input as original
from ..quality import cloud_input
from ..quality.cloud_profile import CloudWire
from . import compact, gather, osr3_input, ready3


def versions(reader, mode):
    if mode != "OSR3":
        return compact.versions(reader, mode)
    provider = ready3 if reader == "iocp" else osr3_input
    return dict(provider.versions(reader), worker=gather.digest(Path(__file__)))


def publisher(spec, grid, key, reader):
    # The OSR3 queue has its own DLL and cannot overwrite an older reader.
    provider = ready3 if reader == "iocp" else osr3_input
    return provider.publisher(spec, grid, key, reader)


def _collect(link, memory, stop, spec, grid, reader):
    try:
        key = hashlib.sha256(grid).hexdigest()
        rx = publisher(spec, grid, key, reader)
        rx.delivery = cloud_input.Delivery(memory, link)
        proof = versions(reader, "OSR3")
        rebinds = original.pump(rx, stop, original.bound_socket, lambda: link.send(("bound", key, proof)))
        if rx.dec.validated != rx.delivery.total or proof != versions(reader, "OSR3"):
            raise ValueError("missing OSR3 delivery or receiver changed")
        details = dict(rx.details(), relay=rx.delivery.detail(), max_lag_ms=rx.max_delay*1000.,
                       rebinds=rebinds, kernel_loss_known=(rx.epochs == 0), readers=proof)
        if rx.epochs:
            details["discarded_kernel"] = None
        link.send(("end", dict(rx.dec.counts), rx.dec.validated, rx.high_water, details, rx.failure, {}))
        while link.poll(1.):
            if link.recv() == "done":
                break
    except (EOFError, BrokenPipeError):
        pass
    except Exception as err:
        try:
            link.send(("error", type(err).__name__, getattr(err, "winerror", None)))
        except (EOFError, BrokenPipeError, OSError):
            pass
    finally:
        link.close()


@contextmanager
def live(geom, grid, *, reader="direct", transport, on_frame=None):
    if transport != "OSR3":
        # Explicitly permit only modes with an existing E99 receive proof.
        if transport not in compact.MODES:
            raise ValueError("explicit E99 transport required")
        with cloud_input.live(geom, grid, reader=reader, transport=transport, on_frame=on_frame) as rx:
            yield rx
        return
    if not isinstance(geom.wire, CloudWire) or geom.wire.epoch != 99:
        raise ValueError("OSR3 needs a locked E99 profile")
    proof = versions(reader, transport)
    ctx = get_context("spawn")
    memory = ctx.RawArray("B", cloud_input.LENGTH)
    link, writer = ctx.Pipe()
    stop = ctx.Event()
    rx = cloud_input.View(geom, memory)
    rx.on_frame = on_frame
    proc = ctx.Process(target=_collect, args=(writer, memory, stop, geom.wire, grid, reader), daemon=True)
    bridge = threading.Thread(target=rx.receive, args=(link,), daemon=True)
    proc.start()
    writer.close()
    try:
        if not link.poll(25.):
            raise TimeoutError("OSR3 reader init")
        status = link.recv()
        if status != ("bound", hashlib.sha256(grid).hexdigest(), proof) or proof != versions(reader, transport):
            raise RuntimeError("OSR3 reader failed to bind or changed")
        bridge.start()
        yield rx
    finally:
        stop.set()
        proc.join(4.)
        if proc.is_alive():
            proc.terminate()
            proc.join(3.)
            rx.failure = rx.failure or "OSR3 reader stop timeout"
        if not proc.is_alive():
            proc.close()
        if bridge.ident is not None:
            bridge.join(3.)
        link.close()
        ct.memset(ct.addressof(memory), 0, cloud_input.LENGTH)
        if bridge.is_alive():
            raise RuntimeError("OSR3 receiver thread stuck")
