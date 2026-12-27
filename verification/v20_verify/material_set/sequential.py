"""Optional single-slot runner with a separate memory check for the locked EXE.

No synthesis or build. All source, pixel and receipt checks use stage/protocol.
Work only on explicitly selected slot indices, in order. Never replace output.
"""

from argparse import ArgumentParser
import ctypes
import shutil
from time import perf_counter
import stage
from stage import io, write

MIB = 1 << 20


def room_for(dest):
    class Status(ctypes.Structure):
        _fields_ = [("size", ctypes.c_uint32), ("pct", ctypes.c_uint32)] + [
            (key, ctypes.c_uint64)
            for key in ("ram_total", "ram", "commit_total", "commit", "va", "free", "ext")
        ]

    val = Status()
    val.size = ctypes.sizeof(val)
    io.require(ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(val)), "no_memory_readout")
    room = val.ram // MIB, val.commit // MIB, shutil.disk_usage(dest).free // MIB
    print("RAM commit disk MiB", *room, flush=True)
    io.require(
        all(have >= ask for have, ask in zip(room, (1550, 5120, 3072), strict=True)), "low_headroom"
    )


def work(name, idx):
    parent = io.root(name)
    driver, _, _ = io.validate(parent)
    output = io.location(parent, idx)
    if (output / "seal.json").exists():
        print("RETAIN", idx, io.verify_slot(parent, idx), flush=True)
        return
    room_for(parent)
    if not output.exists():
        stage.prepare(name, idx)
    io.raw_check(parent, idx)
    io.require(
        not any((output / f).exists() for f in ("sim.log", "stream.bin", "seal.json")),
        "unfinished slot",
    )
    io.validate(parent)
    room_for(parent)
    print("BEGIN", idx, flush=True)
    start = perf_counter()
    io.core.command([driver / "trial.exe"], output, output / "sim.log")
    elapsed = perf_counter() - start
    io.validate(parent)
    io.paired(parent, idx)

    data = dict(
        initial=io.digest(parent / "start.json"),
        files=io.artifact(parent, idx),
        seconds=round(elapsed, 3),
        runner=io.digest(io.Path(__file__).resolve()),
    )
    write(output / "seal.json", io.text(data))
    print("SEALED", idx, io.verify_slot(parent, idx), round(elapsed, 1), flush=True)


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("name")
    p.add_argument("indices", nargs="+", type=int, choices=range(io.SLOTS))
    a = p.parse_args()
    io.require(len(set(a.indices)) == len(a.indices), "repeated slot")
    for index in a.indices:
        work(a.name, index)
