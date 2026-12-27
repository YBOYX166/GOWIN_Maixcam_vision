"""Shared public contract. No import of the material plan or private fields."""
from hashlib import sha256
from pathlib import Path
import os
import re
import sys

HERE = Path(__file__).resolve().parent
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
sys.path.insert(0, str(HERE.parent / "optical_warp"))
import trial
from target import where, require, text, read, core
from render import warp, np, cv2
from geometry_v11.v20 import hd_probe, wire

cv2.setNumThreads(1)
H, W, N = 720, 1280, 11
SLOTS = 12
FILES = ("pairs.bin", "data.json", "packets.bin", "stream.bin", "sim.log")
KIND = "anonymous_material_OSH4_v1"


def digest(path):
    require(path.resolve() == path and path.is_file(), "missing or indirect source")
    sha = sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(256*1024), b""):
            sha.update(block)
    return sha.hexdigest()


def root(name):
    require(re.fullmatch(r"material_[a-z0-9_]{1,20}", name), "use material_<name>")
    return where(name)


def location(folder, index):
    require(type(index) is int and 0 <= index < SLOTS, "slot must be 0..11")
    item = folder / f"slot{index:02d}"
    require(item.resolve() == item, "indirect slot")
    return item


def scope(folder, group):
    if group is None:
        return folder / "receipts.json", list(range(SLOTS))
    require(type(group) is int and 0 <= group < 3, "group must be 0..2")
    return folder / f"receipts_{group}.json", list(range(4*group, 4*group+4))


def optics(ref):
    # Only rectified intrinsics and the calibrated stereo offset are public.
    left, right = (np.array(ref.optics[k]) for k in ("P1", "P2"))
    require(left.shape == right.shape == (3, 4) and ref.optics["size"] == [W, H]
            and np.isclose(right[0, 3], -right[0, 0]*ref.optics["baseline_mm"]), "rectification")
    return hd_probe.camera(dict(fx=left[0, 0], fy=left[1, 1], cx=left[0, 2], cy=left[1, 2],
        d_cx=left[0, 2]-right[0, 2], baseline_mm=ref.optics["baseline_mm"], width=W, height=H),
        require_hd=True)


def fixture():
    driver, ref, _ = trial.verify("optics")
    require((driver/"packets.bin").read_bytes() == b"".join(warp.datagrams(ref.grid, 1)),
            "wrong warp32 packets")
    sources = [HERE / f for f in ("recipe.py", "radiance.py", "protocol.py",
                                  "stage.py", "material_reader.py")]
    sources.extend([Path(trial.__file__), Path(trial.__file__).parent/"render.py",
                    Path(trial.__file__).parent/"target.py", Path(core.__file__),
                    Path(wire.__file__), Path(hd_probe.__file__)])
    sources.extend(driver / f for f in ("trial.exe", "setup.json", "packets.bin"))
    stamps = {f.relative_to(core.ROOT).as_posix():digest(f) for f in sources}
    return driver, ref, stamps


def validate(folder):
    driver, ref, stamps = fixture()
    record = read(folder / "start.json")
    require(record["kind"] == KIND and record["sources"] == stamps and
            record["synthetic"] and not record["physical"] and not record["blind"]
            and record["cam"] == optics(ref) and record["slots"] == SLOTS and
            digest(folder/"packets.bin") == digest(driver/"packets.bin"), "changed material fixture")
    return driver, ref, record


def native_hashes(pair):
    require(pair.shape == (H, W, 2) and pair.dtype == np.uint8, "native Y8")
    return [sha256(np.ascontiguousarray(pair[:, :, eye])).hexdigest() for eye in (0, 1)]


def raw_check(folder, index):
    item = location(folder, index)
    record = read(item/"data.json")
    source = item/"pairs.bin"
    require(source.stat().st_size == N*W*H*2 and record["index"] == index
            and record["initial"] == digest(folder/"start.json") and record["binary"] == digest(source)
            and digest(item/"packets.bin") == digest(folder/"packets.bin"), "different raw input")
    fps = []
    with source.open("rb") as stream:
        for _ in range(N):
            pair = np.frombuffer(stream.read(W*H*2), dtype=np.uint8).reshape(H, W, 2)
            fps.append(native_hashes(pair))
    require(fps == record["eyes"] and len(set(k for row in fps for k in row)) == N*2,
            "duplicate or mismatched exposure")
    return record


def paired(folder, index):
    item = location(folder, index)
    data = raw_check(folder, index)
    # The original Verilator footer is fixed. Every material exposure,
    # including dense #11, is unique and compared directly to its input.
    log = (item/"sim.log").read_text("ascii").strip().splitlines()
    require(len(log) == 13 and log[-1] == "PASS optical 10 images + 1 dense repeat"
            and all(s.startswith(f"id={i} row={1728 if i<11 else 1280} n=921600 ")
                    for i, s in enumerate(log[1:-1], 1)), "native chain did not finish")
    raw, cooked = item/"pairs.bin", item/"stream.bin"
    require(cooked.resolve() == cooked and cooked.stat().st_size == N*W*H*7
            and wire.DTYPE.itemsize == 7, "stream layout")
    with raw.open("rb") as a, cooked.open("rb") as b:
        for _ in range(N):
            source = np.frombuffer(a.read(H*W*2), dtype=np.uint8).reshape(H, W, 2)
            output = np.frombuffer(b.read(H*W*7), dtype=np.uint8).reshape(H, W, 7)
            require(np.array_equal(source, output[:, :, :2]), "Verilator reordered input")
    return data


def artifact(folder, index):
    item = location(folder, index)
    return {k:digest(item/k) for k in FILES}


def verify_slot(folder, index, expected=None):
    item = location(folder, index)
    receipt = digest(item/"seal.json")
    require(expected is None or expected == receipt, "slot receipt")
    record = read(item/"seal.json")
    require(record["files"] == artifact(folder, index) and
            record["initial"] == digest(folder/"start.json"), "changed material slot")
    paired(folder, index)
    return receipt
