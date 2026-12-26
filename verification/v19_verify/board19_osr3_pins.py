"""Five-clock OSR3 DUT with the exact signed Guard42 synthetic drivers."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess

import board19_osr3_stage as design
from board19_pins import CASES, CONTROLS, acquire, change, check, command, create, pins, raw, sha

PROGRAMS = ("classic", "servo", "stream")
# The OSR3 pair encoder specifies 1 ns / 1 ps. Give the legacy modules
# without a directive the same unit. Do not suppress TIMESCALEMOD or
# override explicit RTL units. Keep prior() tied to the original controls.
MODEL_CONTROLS = (*CONTROLS, "--timescale", "1ns/1ps")
home = lambda project: design.folder(project, "pins")


def prior():
    report = design.reference()
    earlier = json.loads(design.pinned(design.PINS / "packets.json", report["trace"]))
    trial = json.loads(design.pinned(design.PINS / "trial.json", earlier["trial"]))
    long = json.loads(design.pinned(design.STREAM / "continuous.json", design.STEADY))
    proof = json.loads(design.pinned(design.STREAM / "fixture.json", long["model"]))
    check(earlier["run"] == long["run"] == proof["run"] == design.BASE
          and trial["project"] == design.ASSEMBLY and earlier["physical"] is False
          and long["hardware"] is False and long["simulated"] is True and long["exposures"] == 50
          and earlier["complete"] == 34 and earlier["bad_lines"] == 6 and earlier["scans"] == 55
          and [row["index"] for row in earlier["tests"]] == list(range(8))
          and trial["flags"] == list(CONTROLS) and trial["reference"] == pins.EXPECTED
          and proof["predecessor"]["synthetic"] is True and not proof["predecessor"]["run_on_board"],
          "invalid or incomplete synthetic baseline")
    return earlier, trial, long, proof


def adapt(driver, long=False):
    # Narrow patterns protect the 1280-wide video raster and 1279-byte
    # deliberate short *camera* line. Only transport accounting may change.
    for old, new, count in ((b"1366", b"1478", 2), (b"1378", b"1490", 1), (b"2160u", b"2592u", 1),
                            (b"*1280", b"*1067", 2), (b"?1279:0", b"?1066:0", 1)):
        driver = change(driver, old, new, count)
    if long:
        driver = change(driver, b"packets%1280", b"packets%1067")
        driver = change(driver, b"packets/1280", b"packets/1067")
    check(b"?1279:1280" in driver and b"1280*720" in driver, "DVP or panel width changed")
    return driver


def fixture(project):
    manifest = design.verify(project)
    _, trial, _, long = prior()
    src = design.PINS / "src"
    files = {name: raw(project / "src" / name) for name in manifest["hdl"]
             if name.endswith((".v", ".vh", ".hex")) and name != pins.TOP}
    for name in (pins.HARN, "classic.cpp", "servo.cpp"):
        body = design.pinned(src / name, trial["inputs"][name])
        files[name] = body if name == pins.HARN else adapt(body)
    files["stream.cpp"] = adapt(design.pinned(design.STREAM / "stream.cpp", long["driver"]), True)
    check(files[pins.HARN].count(b"contest_path_v9 engine(") == 1
          and b"engine.outq.wp-engine.outq.rp" in files[pins.HARN]
          and sum(name.endswith(".v") for name in files) == 61, "incomplete DVP harness")
    stimulus = pins.stimuli()
    check(len(stimulus) == 5 * 640 * 480 * 2 and sha(stimulus * 10) == long["predecessor"]["stimulus"],
          "synthetic stimuli drift")
    vectors = [row["tv"] for row in pins.vectors()["rows"]]
    check(len(vectors) == 8 and [str(v) for v in (vectors[0][0], 50, vectors[0][1], 0, 0)] == long["args"],
          "wrong camera clocks or stream setup")
    record = dict(run=project.name, assembly=sha(raw(project / "assembly.json")),
                  tools=design.tool_check(project), input_files={k: sha(v) for k, v in files.items()},
                  flags=list(MODEL_CONTROLS), stimulus=sha(stimulus), vectors=vectors, long_args=long["args"],
                  rollback=design.RECEIPT, synthetic=True, physical=False)
    return files, record, stimulus


def artifacts(project):
    root = home(project)
    obj = root / "obj"
    logs = [root / (name + ".log") for name in (*PROGRAMS, "verilate", "compile")]
    exes = [obj / (name + ".exe") for name in PROGRAMS]
    generated = sorted(p for p in obj.iterdir() if p.suffix in (".cpp", ".h", ".o"))
    check(len(generated) >= 10 and all((obj / (src.stem + ".o")).is_file()
                                      for src in generated if src.suffix == ".cpp"), "missing model objects")
    return {path.relative_to(root).as_posix(): sha(raw(path)) for path in [*logs, *exes, *generated]}


def audited(project):
    root = home(project)
    files, record, _ = fixture(project)
    check(raw(root / "trial.json") == design.dump(record)
          and {p.name: raw(p) for p in (root / "src").iterdir()} == files, "changed driver or model")
    check(raw(root / "signed.json") == design.dump(artifacts(project)), "changed simulator build")
    return sha(raw(root / "signed.json"))


def compile_model(project):
    files, record, _ = fixture(project)
    root = home(project)
    src, obj = root / "src", root / "obj"
    root.mkdir()
    src.mkdir()
    obj.mkdir()
    for name, data in files.items():
        create(src / name, data)
    create(root / "trial.json", design.dump(record))
    oss, mingw = design.OSS, design.MINGW
    vroot = oss / "share/verilator"
    inc = vroot / "include"
    env = dict(os.environ, PATH=os.pathsep.join([str(mingw), str(oss / "bin"), os.environ["PATH"]]),
               VERILATOR_ROOT=vroot.as_posix())
    command([oss / "bin/verilator_bin.exe", "--cc", "--Mdir", obj.as_posix(),
             "--top-module", "tb_dvp_v11", *MODEL_CONTROLS, *(p.as_posix() for p in sorted(src.glob("*.v")))],
            src, env, root / "verilate.log")
    cc = [mingw / "g++.exe", "-std=c++17", "-Wno-attributes", "-O2",
          "-I" + obj.as_posix(), "-I" + inc.as_posix(), "-I" + (inc / "vltstd").as_posix()]
    cpp = [inc / "verilated.cpp", inc / "verilated_threads.cpp", *sorted(obj.glob("*.cpp"))]
    check(len(cpp) >= 4 and len({p.stem for p in cpp}) == len(cpp), "invalid generated unit set")
    command([*cc, "-c", *cpp], obj, env, root / "compile.log")
    objects = [obj / (p.stem + ".o") for p in cpp]
    for name in PROGRAMS:
        command([*cc, src / (name + ".cpp"), *objects, "-lpsapi", "-o", obj / (name + ".exe")],
                obj, env, root / (name + ".log"))
    create(root / "signed.json", design.dump(artifacts(project)))
    return audited(project)


def simulate(project, cases, continuous, jobs):
    identity = audited(project)
    _, meta, stimulus = fixture(project)
    root = home(project)

    def launch(name, program, args, data):
        dst = design.folder(project, "stream") if name == "stream" else root / name
        check(dst.resolve() == dst, "indirect replay path")
        dst.mkdir()
        cmd = [root / "obj" / (program + ".exe"), *map(str, args)]
        with (dst / "trace.txt").open("xb") as trace, (dst / "packets.bin").open("xb") as output:
            run = subprocess.run(cmd, cwd=root, input=data, stdout=output, stderr=trace, timeout=10800,
                                 creationflags=subprocess.CREATE_NO_WINDOW | subprocess.IDLE_PRIORITY_CLASS)
        if name == "refusal":
            log = raw(dst / "trace.txt")
            check(run.returncode != 0 and b"ERROR 8192 1 1 1" in log and b"FRAME " not in log
                  and b"transport or camera state" in log and not raw(dst / "packets.bin"),
                  "invalid out-of-lock control")
        else:
            check(run.returncode == 0, "failed scenario: " + name)
        create(dst / "execution.json", design.dump(dict(run=project.name, model=identity, case=name,
                program=program, args=list(map(str, args)), stimulus=sha(data), exit=run.returncode,
                trace=sha(raw(dst / "trace.txt")), wire=sha(raw(dst / "packets.bin")))))
        print("completed", name, flush=True)

    def one(index):
        skew, phase, fault, line = meta["vectors"][index]
        servo = index == acquire.CASE
        if servo:
            launch("refusal", "classic", (skew, 5, phase, fault, line), stimulus)
            fault += acquire.OFFSET
        launch(str(index), "servo" if servo else "classic", (skew, 5, phase, fault, line), stimulus)

    check(len(set(cases)) == len(cases), "duplicate scenario")
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(one, cases))
    if continuous:
        launch("stream", "stream", meta["long_args"], stimulus * 10)
    check(identity == audited(project), "changed model during replay")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--cases", type=int, choices=CASES, nargs="+", default=[])
    p.add_argument("--continuous", action="store_true")
    p.add_argument("--jobs", type=int, choices=(1, 2), default=1)
    a = p.parse_args()
    project = design.run_path(a.run)
    if a.compile:
        print("built", compile_model(project), flush=True)
    if a.cases or a.continuous:
        simulate(project, a.cases, a.continuous, a.jobs)
    print("verified", audited(project))
