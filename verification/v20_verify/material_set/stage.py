"""Material creation and sequential Verilator invocation. No live equipment."""
import argparse
from time import perf_counter
from secrets import randbits

import protocol as io
from target import write, room
from render import eyes
from recipe import create
from radiance import exposures

io.cv2.setNumThreads(1)


def init(name, tier, seed):
    folder = io.root(name)
    io.require(not folder.exists(), "an existing schedule cannot be replaced")
    path, ref, stamps = io.fixture()
    private = create(randbits(96) if seed is None else seed, tier, eyes(ref, "fitted"))
    folder.mkdir()
    guard = folder / "custody"
    guard.mkdir()
    write(guard/"plan.json", io.text(private))
    write(folder/"packets.bin", (path/"packets.bin").read_bytes())
    record = dict(kind=io.KIND, synthetic=True, physical=False, blind=False,
                  slots=io.SLOTS, sources=stamps, cam=io.optics(ref),
                  numpy=io.np.__version__, opencv=io.cv2.__version__,
                  schedule_commit=io.digest(guard/"plan.json"))
    write(folder/"start.json", io.text(record))
    print("INITIAL", name, io.digest(folder/"start.json"), flush=True)


def prepare(name, index):
    folder = io.root(name)
    _, ref, initial = io.validate(folder)
    secret = folder/"custody/plan.json"
    slot = io.location(folder, index)
    io.require(not slot.exists(), "new raw slot required")
    io.require(initial["numpy"] == io.np.__version__ and initial["opencv"] == io.cv2.__version__
               and initial["schedule_commit"] == io.digest(secret), "changed recipe environment")
    schedule = io.read(secret)
    common, item = schedule["common"], schedule["slots"][index]
    io.require(item["index"] == index, "wrong private record")
    optics = eyes(ref, "fitted")
    slot.mkdir()
    write(slot/"packets.bin", (folder/"packets.bin").read_bytes())
    records = []
    with (slot/"pairs.bin").open("xb") as out:
        for picture in exposures(common, item, optics):
            records.append(io.native_hashes(picture))
            out.write(picture)
    io.require(len(records) == io.N and initial["schedule_commit"] == io.digest(secret),
               "not all static and challenge frames present")
    write(slot/"data.json", io.text(dict(initial=io.digest(folder/"start.json"), index=index,
          binary=io.digest(slot/"pairs.bin"), eyes=records)))
    io.raw_check(folder, index)
    print("Y8", index, io.digest(slot/"data.json"), flush=True)


def run(name, index):
    folder = io.root(name)
    driver, _, _ = io.validate(folder)
    slot = io.location(folder, index)
    io.raw_check(folder, index)
    io.require(not any((slot/key).exists() for key in ("sim.log", "stream.bin", "seal.json")),
               "previous simulation outputs exist")
    print("START", index, "KiB", room(), flush=True)
    t = perf_counter()
    io.core.command([driver/"trial.exe"], slot, slot/"sim.log")
    elapsed = perf_counter()-t
    io.validate(folder)
    io.paired(folder, index)
    write(slot/"seal.json", io.text(dict(initial=io.digest(folder/"start.json"),
          files=io.artifact(folder, index), seconds=round(elapsed, 3))))
    print("SEALED", index, io.digest(slot/"seal.json"), round(elapsed, 1), flush=True)


def one(name, index):
    folder = io.root(name)
    slot = io.location(folder, index)
    if (slot/"seal.json").exists():
        io.validate(folder)
        print("RETAIN", index, io.verify_slot(folder, index), flush=True)
        return
    if not slot.exists():
        prepare(name, index)
    run(name, index)


def finish(name, group=None):
    folder = io.root(name)
    io.validate(folder)
    target, ids = io.scope(folder, group)
    completed = [io.verify_slot(folder, k) for k in ids]
    io.require(len(set(completed)) == len(ids), "slot duplicate")
    records = [io.read(io.location(folder, k)/"data.json")["eyes"] for k in ids]
    unique = {token for group_frames in records for row in group_frames for token in row}
    io.require(len(unique) == 2*io.N*len(ids), "exposure reuse")
    report = dict(initial=io.digest(folder/"start.json"), kind=io.KIND,
                  group=group, slots=completed)
    if target.exists():
        io.require(io.read(target) == report, "inconsistent existing receipt")
    else:
        write(target, io.text(report))
    print("READY", name, target.name, io.digest(target), flush=True)


def batch(name, group):
    folder = io.root(name)
    _, ids = io.scope(folder, group)
    for index in ids:
        one(name, index)
    finish(name, group)


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    commands = arg.add_subparsers(required=True)
    for command in (init, prepare, run, one, batch, finish):
        p = commands.add_parser(command.__name__)
        p.set_defaults(handler=command)
        p.add_argument("name")
        if command == init:
            p.add_argument("--tier", type=int, choices=(1000, 2000, 3000), default=3000)
            p.add_argument("--seed", type=int, default=None, help="optional synthetic replication only")
        elif command == batch:
            p.add_argument("group", type=int, choices=(0, 1, 2))
        elif command != finish:
            p.add_argument("index", type=int, choices=range(io.SLOTS))
    options = vars(arg.parse_args())
    options.pop("handler")(**options)


if __name__ == "__main__":
    main()
