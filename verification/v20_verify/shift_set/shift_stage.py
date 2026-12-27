"""Owner-run, synthetic only. No build, hardware, raw imports or old plans."""
from argparse import ArgumentParser
from time import perf_counter
import shift_reader as public
from shift_reader import io, write, require, digest, read, text, IDS
from shift_motion import fresh, check, commitments, build
from render import eyes
from radiance import exposures
from target import room


def init(suite):
    folder = public.root(suite)
    require(not folder.exists(), "new_suite_required")
    driver, ref, sources = io.fixture()
    plan = fresh(ref)
    folder.mkdir()
    private = folder/"truth"
    private.mkdir()
    write(private/"sealed.json", text(plan))
    write(folder/"packets.bin", (driver/"packets.bin").read_bytes())
    record = dict(kind=io.KIND, suite=suite, synthetic=True, physical=False, blind=False,
                  slots=io.SLOTS, instrument=public.instrument(driver, ref),
                  sources=sources, cam=io.optics(ref), numpy=io.np.__version__,
                  opencv=io.cv2.__version__, commitments=commitments(plan),
                  schedule_commit=digest(private/"sealed.json"))
    write(folder/"start.json", text(record))
    public.validate(suite)
    print("INITIAL", suite, digest(folder/"start.json"), flush=True)


def private_plan(folder, ref, start):
    path = folder/"truth"/"sealed.json"
    require(digest(path) == start["schedule_commit"], "wrong_truth")
    plan = read(path)
    require(commitments(plan) == start["commitments"] and
            build(plan["seed"], eyes(ref, "fitted")) == plan, "pose_binding")
    check(plan, ref)
    return plan


def raw(suite, index, *, verify=False):
    require(type(index) is int and index in IDS, "index")
    folder, _, ref, start = public.validate(suite)
    item = io.location(folder, index)
    require(item.exists() == verify, "refuse_overwrite")
    initial = digest(folder/"start.json")
    if verify:
        public.check_commitment(index, start, io.raw_check(folder, index))
    plan = private_plan(folder, ref, start)
    room()
    if not verify:
        item.mkdir()
        write(item/"packets.bin", (folder/"packets.bin").read_bytes())
    hashes = []
    with (item/"pairs.bin").open("rb" if verify else "xb") as stream:
        for picture in exposures(plan["common"], plan["slots"][index], eyes(ref, "fitted")):
            hashes.append(io.native_hashes(picture))
            if verify:
                require(stream.read(picture.nbytes) == picture.tobytes(), "optical_origin")
            else:
                stream.write(picture)
    require(len(hashes) == io.N and digest(folder/"start.json") == initial
            and start["schedule_commit"] == digest(folder/"truth"/"sealed.json"),
            "changed_during_generation")
    if not verify:
        write(item/"data.json", text(dict(index=index, initial=initial, eyes=hashes,
              binary=digest(item/"pairs.bin"), pose_commitment=start["commitments"][index])))
    record = io.raw_check(folder, index)
    public.check_commitment(index, start, record)
    require(hashes == record["eyes"], "wrong_pair")
    print("ORIGIN" if verify else "Y8", index, digest(item/"data.json"), flush=True)


def work(suite, index):
    require(type(index) is int and index in IDS, "index")
    folder, driver, _, start = public.validate(suite)
    slot = io.location(folder, index)
    if (slot/"seal.json").exists():
        public.check_commitment(index, start, read(slot/"data.json"))
        print("RETAIN", index, io.verify_slot(folder, index), flush=True)
        return
    if not slot.exists():
        raw(suite, index)
    data = io.raw_check(folder, index)
    public.check_commitment(index, start, data)
    initial = digest(folder/"start.json")
    require(not any((slot/key).exists() for key in ("stream.bin", "sim.log", "seal.json")),
            "incomplete_prior_run")
    print("BEGIN", index, "KiB", room(), flush=True)
    t0 = perf_counter()
    io.core.command([driver/"trial.exe"], slot, slot/"sim.log")
    elapsed = perf_counter()-t0
    require(public.validate(suite)[-1] == start and digest(folder/"start.json") == initial
            and data == io.paired(folder, index), "source_changed_during_RTL")
    write(slot/"seal.json", text(dict(initial=initial, files=io.artifact(folder,index),
          seconds=round(elapsed,3))))
    print("SEALED", index, io.verify_slot(folder,index), round(elapsed,1), flush=True)


def finish(suite):
    folder, _, _, start = public.validate(suite)
    hashes, unique = [], set()
    for i in IDS:
        hashes.append(io.verify_slot(folder, i))
        record = read(io.location(folder, i)/"data.json")
        public.check_commitment(i, start, record)
        unique.update(eye for row in record["eyes"] for eye in row)
    require(len(set(hashes)) == 4 and len(unique) == 88, "missing_or_repeated")
    report = dict(initial=digest(folder/"start.json"), kind=io.KIND, group=0, slots=hashes,
                  shift=public.KIND, suite=suite)
    path = folder/"receipts_0.json"
    if not path.exists():
        write(path, text(report))
    require(read(path) == report, "changed_receipt")
    seal = digest(path)
    public.receipt(suite, seal)
    print("READY", suite, seal, flush=True)


def main():
    p = ArgumentParser()
    p.add_argument("action", choices=("init", "raw", "work", "all", "finish", "verify-rays"))
    p.add_argument("suite")
    p.add_argument("slots", nargs="*", type=int)
    a = p.parse_args()
    require(set(a.slots).issubset(IDS) and len(set(a.slots)) == len(a.slots), "invalid_indices")
    require(not a.slots or a.action in ("work", "raw", "verify-rays"), "unexpected_indices")
    if a.action == "init":
        return init(a.suite)
    if a.action == "finish":
        return finish(a.suite)
    for i in a.slots or IDS:
        if a.action in ("raw", "verify-rays"):
            raw(a.suite, i, verify=a.action == "verify-rays")
        else:
            work(a.suite, i)
    if a.action == "all":
        finish(a.suite)


if __name__ == "__main__":
    main()
