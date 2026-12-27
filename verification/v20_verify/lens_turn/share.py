"""Small-memory run mode for a prebuilt Windows executable. No synthesis.

This runner is for overlap with independent jobs. The original standalone
runner additionally reserves enough space to recompile and requires no PDS.
No edits to the frozen challenge, EXE, grid, recipe or input generator.
"""

from __future__ import annotations
from argparse import ArgumentParser
import os
import ctypes
import shutil
import time

import optics_run as o

MiB = 1 << 20


def resources(dest):
    class Memory(ctypes.Structure):
        _fields_ = [("size", ctypes.c_uint32), ("pct", ctypes.c_uint32)] + [
            (k, ctypes.c_uint64)
            for k in ("total", "ram", "commit_total", "commit", "virt", "addr", "res")
        ]

    m = Memory()
    m.size = ctypes.sizeof(m)
    o.require(ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)), "memory query failed")
    return m.ram // MiB, m.commit // MiB, shutil.disk_usage(dest).free // MiB


def light_run(name, index):
    parent, src, _ = o.check(name)
    folder = o.slot(parent, index)
    path = src / "trial.exe"
    o.require(path.is_file() and path.resolve() == path, "unbound binary")
    o.require(
        not any((folder / k).exists() for k in ("stream.bin", "sim.log", "seal.json")),
        "output already exists",
    )
    ram, mem, disk = resources(folder)
    print("begin", index, "RAM / commit / disk headroom MiB", ram, mem, disk, flush=True)
    # Check this executable's footprint, not that of a fresh PDS job.
    # A trial worker uses ~16 MiB; keep >1 GiB free for Python verification
    # (11 read-only mapped images and optional page cache) and other jobs.
    o.require(ram >= 1024 and mem >= 3072 and disk >= 3072, "insufficient memory/disk")
    t = time.perf_counter()
    o.core.command([path], folder, folder / "sim.log")
    elapsed = time.perf_counter() - t
    o.slot(parent, index)
    o.check(name)
    o.validate_log(folder)
    kw = dict(mode="r", dtype="u1")
    raw = o.np.memmap(folder / "pairs.bin", shape=(11, 720, 1280, 2), **kw)
    out = o.np.memmap(folder / "stream.bin", shape=(11, 720, 1280, 7), **kw)
    o.require(
        all(o.np.array_equal(a, b[:, :, :2]) for a, b in zip(raw, out, strict=True))
        and not o.np.array_equal(out[9], out[10]),
        "raw pairing or duplicate",
    )
    del raw, out
    o.write(folder / "seal.json", o.text(dict(seconds=round(elapsed, 3), files=o.seal(folder))))
    print("Finished", index, o.fingerprint(folder / "seal.json"), round(elapsed, 1), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("slots", type=int, nargs="*")
    a = parser.parse_args()
    seq = a.slots or list(range(8))
    o.require(
        os.name == "nt"
        and a.name not in ("optics", "fit")
        and len(set(seq)) == len(seq)
        and set(seq) <= set(range(8)),
        "invalid trial",
    )
    for i in seq:
        light_run(a.name, i)
