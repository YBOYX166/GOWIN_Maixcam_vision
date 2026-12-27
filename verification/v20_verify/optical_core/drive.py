"""Verilated D96/Q6 on 8 synthetic binocular exposures per pose.

Only raw left/right grayscale bytes go to RTL. Analytic depth can be
re-rendered for comparisons under the same input fingerprint. No device.
"""
import argparse
import json
from pathlib import Path
import re
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent/"core"), str(HERE.parent/"geometry")]
import run as core
import hd_scene as sim
import pose_scene as optical
from hd_scene import cv2, np
from hd_predict import fingerprint, digest, write, require

OUT = core.ROOT/".sim_out/v20/optical"
MODEL = core.OUT/"model"


def capture_plan():
    # Three poses of the same specimen in every simulated setup.
    for i, (d, form, mode) in enumerate(((1000, "regular", "hd_crop"),
                                       (2000, "large", "hd_crop"),
                                       (3000, "large", "hd_crop"),
                                       (500, "pilot", "hd_wide"))):
        for j, angle in enumerate((15.,40.,65.)):
            yield sim.Scene(d, angle, "print", form, 1710500+i*3+j), mode, 271+i
    yield sim.Scene(2000, 0., "empty", "empty", 1710550), "hd_crop", None


def generated(index):
    item, mode, art = list(capture_plan())[index]
    cam = sim.camera(mode)
    return optical.prepare(item, cam, art, False), cam


def sources():
    paths = [HERE/"optical.cpp", Path(__file__), Path(sim.__file__), Path(optical.__file__),
             core.HERE/"driver.cpp", MODEL/"model.json", MODEL/"sources.json"]
    return {f.relative_to(core.ROOT).as_posix():digest(f) for f in paths}


def compile_driver(folder):
    expected = json.loads((MODEL/"sources.json").read_bytes())
    # The first unparameterised V20 model recorded only source hashes.
    require(expected.get("top",core.TOP)==core.TOP and not expected.get("parameters") and
            expected["synthetic"] and not expected["physical"] and
            (MODEL / "obj" / ("V"+core.TOP+".h")).is_file() and
            expected["sources"]=={k:core.sha(v) for k,v in core.select_sources().items()},
            "model mismatch: build the default core first")
    obj = MODEL/"obj"
    objects = json.loads((MODEL/"model.json").read_bytes())
    for name,checksum in objects.items():
        require(Path(name).name==name and name.endswith(".o") and digest(obj/name)==checksum,
                "rebuild core model")
    core.write(folder/"link.rsp", "".join(f'"{(obj/name).as_posix()}"\n' for name in objects))
    exe = folder/"optical.exe"
    core.command([*core.CC, "-I"+obj.as_posix(), "-I"+core.HERE.as_posix(),
                  HERE/"optical.cpp", "@link.rsp", "-lpsapi", "-o", exe], folder, folder/"link.log")
    return exe


def one(index, dst, exe, code):
    dst.mkdir()
    frames, cam = generated(index)
    expected = fingerprint(frames)
    with (dst/"pair.bin").open("xb") as fp:
        for frame in frames:
            fp.write(np.stack((frame["raw_left"],frame["raw_right"]),axis=-1))
    del frames
    inputs = digest(dst/"pair.bin")
    t = time.perf_counter()
    core.command([exe], dst, dst/"sim.log", timeout=3600)
    seconds = time.perf_counter()-t
    q6 = dst/"q6.bin"
    require(q6.stat().st_size==8*1280*720*7 and
            (dst/"sim.log").read_text("ascii").splitlines()[-1].startswith("PASS 8"),
            "incomplete RTL output")
    require(inputs==digest(dst/"pair.bin") and code==sources(), "provenance")
    head = write(dst/"receipt.json",dict(inputs=inputs, matched_reference=expected,
                 q6=digest(q6), events=digest(dst/"sim.log"), cam=cam, index=index,
                 virtual_grid=True, synthetic_images=True, rtl=True, physical=False,
                 seconds=seconds))
    print(index, round(seconds,1), head, flush=True)
    return head


def main(name, ids):
    cv2.setNumThreads(1)
    require(re.fullmatch("[a-z][a-z0-9_]{0,23}",name) and ids and
            len(set(ids))==len(ids) and all(i in range(len(list(capture_plan()))) for i in ids),
            "fresh trial label and distinct indices required")
    folder=OUT/name
    require(folder.resolve()==folder,"redirected")
    folder.mkdir(parents=True)
    code=sources()
    exe=compile_driver(folder)
    seal=write(folder/"trial.json",dict(code=code, binary=digest(exe), ids=ids,
                                         builder=digest(Path(core.__file__))))
    entries=[]
    print("BEGIN", name, seal, flush=True)
    for index in ids:
        entries.append(one(index, folder/f"view{index:02d}", exe, code))
    require(code==sources() and digest(exe)==json.loads((folder/"trial.json").read_text())["binary"],
            "mixed trial")
    print("END", write(folder/"complete.json",dict(start=seal, receipts=entries)), flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("indices", type=int,nargs="+")
    args=ap.parse_args()
    main(args.name,args.indices)
