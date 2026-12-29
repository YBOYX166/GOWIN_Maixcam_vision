"""Fresh, paired synthetic exposure acquisition with a previously built host model.

Never compiles or opens a board. One slot in memory, one CPU worker. Existing
sealed slots are verified and retained, not simulated again. No field inputs.
"""
from argparse import ArgumentParser
from time import perf_counter

import contract as c
from contract import SCOPE, DESIGN, SOURCES, io, require, digest, read, text, write, token
import lift
from radiance import exposures
from render import eyes
from target import room as check_idle


def design(key, ref):
    require(tuple(SOURCES) == lift.KEYS and lift.DELTA_MM == DESIGN["height_change_mm"],
            "plan_scope")
    original = lift.original(key, ref)
    commit = token(original)
    raised = lift.transform(original, ref)
    require(token(original) == commit and len(raised["slots"]) == len(c.slots(key)) and
            raised["seed"] == original["seed"] and raised["tier"] == original["tier"],
            "wrong_pair")
    return raised


def header(code, key, binding, plan):
    _, ref, sources = binding
    return dict(**SCOPE, code=code, key=key, baseline=SOURCES[key],
                profile=sources, cam=io.optics(ref), design=DESIGN,
                versions=[io.np.__version__, io.cv2.__version__],
                plan_token=token(plan), captures=[token([k, v]) for k, v in enumerate(plan["slots"])])


def initialize(code, key, binding, plan):
    root = c.folder(code, key)
    body = header(code, key, binding, plan)
    if not root.exists():
        root.mkdir(parents=True, exist_ok=False)
        write(root/"packets.bin", (binding[0]/"packets.bin").read_bytes())
        write(root/"start.json", text(body))
    require(body == c.check_start(code, key, binding=binding), "changed_specification")
    return body


def materialize(root, ref, index, start, plan):
    """If a complete raw slot is present it must reproduce from scratch."""
    path = io.location(root, index)
    exists = path.exists()
    if not exists:
        path.mkdir()
        write(path/"packets.bin", (root/"packets.bin").read_bytes())
    else:
        io.raw_check(root, index)
    ids = []
    with (path/"pairs.bin").open("rb" if exists else "xb") as f:
        for frame in exposures(plan["common"], plan["slots"][index], eyes(ref, "fitted")):
            ids.append(io.native_hashes(frame))
            if exists:
                require(f.read(frame.nbytes) == frame.tobytes(), "unpaired_radiance")
            else:
                f.write(frame)
    require(len(ids) == io.N and read(root/"start.json") == start, "wrong_exposures")
    data = dict(index=index, initial=digest(root/"start.json"), eyes=ids,
                binary=digest(path/"pairs.bin"), capture=start["captures"][index])
    if not exists:
        write(path/"data.json", text(data))
    require(io.raw_check(root, index) == data, "raw_origin")
    return data


def run_slot(code, key, i, binding, start, plan, remaining):
    root = c.folder(code, key)
    slot = io.location(root, i)
    driver, ref, _ = binding
    data = materialize(root, ref, i, start, plan)
    require(not any((slot/file).exists() for file in ("sim.log", "stream.bin", "seal.json")),
            "incomplete_prior_run")
    check_idle()
    peak = c.room(remaining, generate=True)
    require(start == c.check_start(code, key), "sim_source_mismatch")
    t0 = perf_counter()
    print("START", key, i, "parent MiB", peak, flush=True)
    io.core.command([driver/"trial.exe"], slot, slot/"sim.log")
    elapsed = perf_counter()-t0
    require(start == c.check_start(code, key) and io.paired(root, i) == data,
            "changed_during_slot")
    write(slot/"seal.json", text(dict(initial=digest(root/"start.json"),
                                       files=io.artifact(root, i), seconds=round(elapsed, 3))))
    print("SEALED", key, i, io.verify_slot(root, i), "s", round(elapsed, 2), flush=True)


def finish(code, key, start):
    root = c.folder(code, key)
    seals, unique = [], set()
    for i in c.slots(key):
        slot = io.location(root, i)
        if not (slot/"seal.json").is_file():
            return False
        data = read(slot/"data.json")
        require(data["capture"] == start["captures"][i], "unbound_slot")
        unique.update(k for row in data["eyes"] for k in row)
        seals.append(io.verify_slot(root, i))
    require(len(unique) == len(seals)*io.N*2, "reused_exposure")
    r = c.complete(code, key, start, seals)
    path = root/"receipts.json"
    if not path.exists():
        write(path, text(r))
    require(r == read(path), "changed_suite")
    print("READY", key, len(seals), digest(path), flush=True)
    return True


def generate(code, count):
    require(0 <= count <= 28, "bad_count")
    c.room(28, generate=True)
    binding = c.profile()
    # Check every camera and control before creating any exposure.
    plans = {k: design(k, binding[1]) for k in SOURCES}
    print("PLAN", code, {k: token(v) for k, v in plans.items()}, flush=True)
    if not count:
        print("CHECK_ONLY", c.room(28, generate=True))
        return
    jobs = [(k, i) for k in SOURCES for i in c.slots(k)]
    starts = {k: initialize(code, k, binding, plans[k]) for k in SOURCES}
    for order, (key, i) in enumerate(jobs):
        root = c.folder(code, key)
        if (io.location(root, i)/"seal.json").is_file():
            continue
        if count == 0:
            break
        c.room(len(jobs)-order, generate=True)
        run_slot(code, key, i, binding, starts[key], plans[key], len(jobs)-order)
        count -= 1
    done = [finish(code, k, starts[k]) for k in SOURCES]
    if all(done):
        book = c.catalogue(code)
        path = c.folder(code)/"catalogue.json"
        if not path.exists():
            write(path, text(book))
        require(read(path) == book, "changed_final_index")
        print("ALL", digest(path), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("code")
    parser.add_argument("--count", type=int, default=0,
                        help="Maximum new slots to issue, in fixed order. Default checks plans only.")
    generate(**vars(parser.parse_args()))
