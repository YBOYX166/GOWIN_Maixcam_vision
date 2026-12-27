"""Re-use a reviewed non-identity Verilator build for a new 3-pose benchmark.

No hardware. Only the synthetic warp32 fixture is admissible. The eight
input pairs and three challenges are independently generated. The executable
gets raw bytes, a diagnostic grid and timing signals, no labels or disparity.
"""

from argparse import ArgumentParser
from pathlib import Path
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "optical_warp"))
import trial
from target import where, require, core, text, write, read, room, fingerprint
from render import eyes, warp
import cartons as design
from cartons import np, cv2

cv2.setNumThreads(1)


def driver():
    # This also validates the Verilated objects, solver inputs and exact
    # grid against the locked synthetic recipe and original source files.
    path, ref, config = trial.verify("optics")
    require(
        (path / "packets.bin").read_bytes() == b"".join(warp.datagrams(ref.grid, 1)),
        "grid byte order",
    )
    files = {
        str(f.relative_to(core.ROOT)): fingerprint(f)
        for f in [
            Path(__file__),
            Path(design.__file__),
            path / "setup.json",
            path / "trial.exe",
            path / "packets.bin",
        ]
    }
    return path, ref, files


def initialize(name):
    src, ref, files = driver()
    root = where(name)
    root.mkdir()
    write(root / "packets.bin", (src / "packets.bin").read_bytes())
    tag = ref.tag()
    write(
        root / "start.json",
        text(
            dict(
                sources=files,
                camera=tag,
                synthetic=True,
                physical=False,
                count=len(list(design.script())),
                opencv=cv2.__version__,
                numpy=np.__version__,
            )
        ),
    )
    print("START", name, fingerprint(root / "start.json"), flush=True)


def check(name):
    src, ref, files = driver()
    root = where(name)
    manifest = read(root / "start.json")
    require(
        manifest["sources"] == files
        and ref.tag() == manifest["camera"]
        and manifest["synthetic"]
        and not manifest["physical"]
        and manifest["count"] == 8
        and (root / "packets.bin").read_bytes() == (src / "packets.bin").read_bytes(),
        "changed_setup",
    )
    return root, src, ref


def prepare(name, index):
    dest, _, ref = check(name)
    items = list(design.script())
    require(0 <= index < len(items), "index")
    scene = items[index]
    folder = dest / f"slot{index:02d}"
    folder.mkdir()
    write(folder / "packets.bin", (dest / "packets.bin").read_bytes())
    keys = []
    with (folder / "pairs.bin").open("xb") as fp:
        for frame in design.video(scene, eyes(ref, "fitted"), index):
            require(frame.shape == (720, 1280, 2) and frame.dtype == np.uint8, "raw")
            fp.write(frame)
            keys.append([core.sha(np.ascontiguousarray(frame[:, :, k])) for k in (0, 1)])

    require(
        len(keys) == 11
        and all(len({item[k] for item in keys}) == 11 for k in (0, 1)),
        "reused exposure",
    )
    write(
        folder / "data.json",
        text(
            dict(
                index=index,
                pixels=keys,
                binary=fingerprint(folder / "pairs.bin"),
                initial=fingerprint(dest / "start.json"),
            )
        ),
    )
    print("Prepared", index, fingerprint(folder / "data.json"), flush=True)


def slot(dest, index):
    folder = dest / f"slot{index:02d}"
    require(folder.resolve() == folder, "indirect folder")
    generation = read(folder / "data.json")
    require(
        generation["initial"] == fingerprint(dest / "start.json")
        and generation["index"] == index
        and generation["binary"] == fingerprint(folder / "pairs.bin")
        and fingerprint(folder / "packets.bin") == fingerprint(dest / "packets.bin"),
        "input mismatch",
    )
    return folder


def run(name, index):
    parent, src, ref = check(name)
    folder = slot(parent, index)
    require(not any((folder / k).exists() for k in ("stream.bin", "sim.log", "seal.json")), "reuse")
    t = perf_counter()
    print("begin", index, "kib", room(), flush=True)
    core.command([src / "trial.exe"], folder, folder / "sim.log")
    elapsed = perf_counter() - t
    slot(parent, index)
    check(name)
    validate_log(folder)
    raw = np.memmap(folder / "pairs.bin", mode="r", dtype="u1", shape=(11, 720, 1280, 2))
    out = np.memmap(folder / "stream.bin", mode="r", dtype="u1", shape=(11, 720, 1280, 7))
    require(
        all(np.array_equal(a, b[:, :, :2]) for a, b in zip(raw, out, strict=True))
        and not np.array_equal(out[9], out[10]),
        "raw pairing or duplicate exposure",
    )
    write(folder / "seal.json", text(dict(seconds=round(elapsed, 3), files=seal(folder))))
    print("Finished", index, fingerprint(folder / "seal.json"), round(elapsed, 1), flush=True)


def validate_log(folder):
    # The driver footer is fixed. Here the final dense trial has new
    # independent sensor noise. The per-eye hashes and stream are checked.
    log = (folder / "sim.log").read_text("ascii").strip().splitlines()
    require(
        log[-1] == "PASS optical 10 images + 1 dense repeat"
        and (folder / "stream.bin").stat().st_size == 11 * 7 * 1280 * 720
        and len(log) == 13
        and all(
            line.startswith(f"id={i} row={1728 if i<11 else 1280} n=921600 ")
            for i, line in enumerate(log[1:-1], 1)
        ),
        "stream incomplete",
    )


def seal(folder):
    return {k: fingerprint(folder / k) for k in ("sim.log", "stream.bin", "data.json", "packets.bin")}


def finish(name):
    root, _, _ = check(name)
    log = []
    used = set()
    for i in range(8):
        folder = slot(root, i)
        validate_log(folder)
        require(read(folder / "seal.json")["files"] == seal(folder), "unsealed")
        for row in read(folder / "data.json")["pixels"]:
            require(len(set(row)) == 2 and used.isdisjoint(row), "nonunique_eye")
            used.update(row)
        log.append(fingerprint(folder / "seal.json"))
    write(root / "receipts.json", text(dict(initial=fingerprint(root / "start.json"), slots=log)))
    print("COMPLETE", fingerprint(root / "receipts.json"), flush=True)


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("name")
    p.add_argument("action", choices=("setup", "prepare", "run", "finish"))
    p.add_argument("slots", type=int, nargs="*")
    a = p.parse_args()
    require(a.name not in ("optics", "fit"), "reserved name")
    if a.action == "setup":
        initialize(a.name)
    elif a.action == "finish":
        finish(a.name)
    else:
        ids = a.slots or list(range(8))
        require(len(set(ids)) == len(ids) and min(ids) >= 0 and max(ids) < 8, "indices")
        for i in ids:
            (prepare if a.action == "prepare" else run)(a.name, i)
