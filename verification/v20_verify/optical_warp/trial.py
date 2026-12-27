"""Generate a reviewed synthetic pair set, link and drive a single RTL process."""
import argparse

from target import HERE, core, where, fingerprint, model, room, text, read, write, require


def source_hashes(folder):
    from render import warp, scenes
    paths = [HERE / name for name in ("trial.py", "render.py", "target.py", "path.cpp")]
    paths += [core.HERE / name for name in ("run.py", "chain.py", "driver.cpp")]
    paths += [core.Path(warp.__file__), core.Path(scenes.__file__),
              core.ROOT/"software/host_pc/calibration_pack_v9.py"]
    paths += [folder / name for name in ("calibration.json", "sources.json", "model.json")]
    return {path.relative_to(core.ROOT).as_posix(): fingerprint(path) for path in paths}


def prepare(name, label):
    ref, build, objs = model(label)
    dest = where(name)
    kib = room()
    from render import raw, PLAN, warp, cv2, np
    before = source_hashes(build)
    dest.mkdir(parents=True)
    obj = build / "obj"
    write(dest/"link.rsp", "".join(f'"{(obj/n).as_posix()}"\n' for n in objs))
    core.command([*core.CC, "-I"+obj.as_posix(), "-I"+core.HERE.as_posix(),
                  HERE/"path.cpp", "@link.rsp", "-lpsapi", "-o", "trial.exe"],
                 dest, dest/"link.log")
    write(dest/"packets.bin", b"".join(warp.datagrams(ref.grid, 1)))
    keys = []
    with (dest/"pairs.bin").open("xb") as fp:
        for tag, z in PLAN:
            a = raw(ref, tag, z)
            require(a.shape == (720, 1280, 2) and a.dtype == np.uint8, "DVP pair shape")
            keys.append(core.sha(a.tobytes()))
            fp.write(a.tobytes())
    require(len(set(keys)) == 10 and keys[-1] == keys[3], "paired protocol")
    require(source_hashes(build) == before, "fixture edit")
    record = dict(model=label, available_kib=kib, calibration=ref.tag(), code=before,
                  numpy=np.__version__, opencv=cv2.__version__, exposures=PLAN, hashes=keys,
                  files={f:fingerprint(dest/f) for f in ("trial.exe","pairs.bin","packets.bin")})
    write(dest/"setup.json", text(record))
    print("PREPARED", name, fingerprint(dest/"setup.json"), flush=True)


def verify(name):
    from render import PLAN
    dest = where(name)
    setup = read(dest/"setup.json")
    ref, build, _ = model(setup["model"])
    require(setup["code"] == source_hashes(build) and setup["calibration"] == ref.tag()
            and [tuple(x) for x in setup["exposures"]] == PLAN, "setup mismatch")
    require(setup["files"] == {f:fingerprint(dest/f) for f in
                              ("trial.exe","pairs.bin","packets.bin")}, "fixture drift")
    return dest, ref, setup


def run(name):
    dest, ref, setup = verify(name)
    require(not any((dest/n).exists() for n in ("stream.bin", "sim.log", "result.json")), "duplicate")
    kib = room()
    print("available KiB", kib, flush=True)
    core.command([dest/"trial.exe"], dest, dest/"sim.log")
    log = (dest/"sim.log").read_text()
    require(log.strip().endswith("PASS optical 10 images + 1 dense repeat") and
            (dest/"stream.bin").stat().st_size == 921600*7*11 and
            setup == verify(name)[2], "incomplete or mixed")
    record = dict(available_kib=kib,
                  files={k:fingerprint(dest/k) for k in ("sim.log","stream.bin","setup.json")})
    write(dest/"result.json", text(record))
    print(log, "DONE", name, fingerprint(dest/"result.json"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--model", default="fit")
    parser.add_argument("--step", choices=("prepare", "run", "all"), default="all")
    args = parser.parse_args()
    if args.step in ("prepare", "all"):
        prepare(args.name, args.model)
    if args.step in ("run", "all"):
        run(args.name)
