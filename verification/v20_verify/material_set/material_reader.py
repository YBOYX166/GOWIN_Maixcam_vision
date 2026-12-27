"""Read only public, independently checked material streams.

For one batch, group is its zero-based anonymous block (0..2) and the
provided hash is that of receipts_<group>.json. The default reads the
complete receipts.json. Indices always refer to the original 12 slots.
"""
import protocol as io


def load(name, seal, group=None):
    folder = io.root(name)
    path, indices = io.scope(folder, group)
    io.require(io.digest(path) == seal, "receipt mismatch")
    _, _, start = io.validate(folder)
    report = io.read(path)
    io.require(report["initial"] == io.digest(folder/"start.json") and
               report["kind"] == io.KIND and report["group"] == group and
               len(report["slots"]) == len(indices) == len(set(report["slots"])), "incomplete batch")
    hashes = set()
    for i, token in zip(indices, report["slots"], strict=True):
        slot = io.location(folder, i)
        io.verify_slot(folder, i, token)
        ids = {k for row in io.read(slot/"data.json")["eyes"] for k in row}
        io.require(len(ids) == 2*io.N and hashes.isdisjoint(ids), "different exposure required")
        hashes.update(ids)
        frames = io.np.memmap(slot/"stream.bin", dtype=io.wire.DTYPE, mode="r",
                              shape=(io.N, io.H, io.W))
        yield i, tuple(frames), dict(start["cam"]), token
        del frames
    io.require(io.digest(path) == seal and report["initial"] == io.digest(folder/"start.json"),
               "changed during reading")
