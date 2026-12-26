"""Independent pin-fault experiment using a frozen Verilated speed48 model.

No arguments only reports the plan. Use --build NAME, --run NAME --case CASE,
then --verify NAME [--case CASE]. Each case has its own one-shot directory.
All measurements are synthetic. No synthesis, download, sockets or sensors.
"""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess

import speed48_trace as tr
from speed48_fault_driver import CASES, transform
import speed48_fault_check as audit

MODEL = tr.run_path("speed48_trace_20261227_a1")
PARENT = "osr3_guard42_20261227_032309_436737_s1"
ARTIFACTS = "226d24d4aa345c5bc3e4adc509ede9a25d804ddbb0b72e74d602764e147e622c"
SUMMARY = {5: "a79cca130282b29950a71d6397291f934e32f53311f484b50084bd578fc133bb",
           50: "673f01bbf684fcf88f9e75f22f4341cde587b5c64df75aa366cfbdfc68311fdc"}
check, dump, sha, create = tr.check, tr.dump, tr.sha, tr.create


def destination(name):
    check(re.fullmatch(r"speed48_fault_[0-9]{8}_[0-9]{6}", name), "use speed48_fault_YYYYMMDD_HHMMSS")
    path = tr.OUT/name
    check(path.resolve() == path, "indirect destination")
    return path


def validate_model():
    """Anchor the *actual* model inventory independently of its adjacent receipts."""
    check(tr.src.PARENT == PARENT, "wrong digital ancestor")
    files, record = tr.fixture()
    check(record["physical"] is False and record["synthetic"] is True and not record["board_top"]
          and record["periods"] == [616000, 133056, 224000, 185625] and record["warmup"] == 4
          and record["max_wait_exclusive"] == 6800, "unexpected digital recipe")
    tr.pinned(MODEL/"artifacts.json", ARTIFACTS)
    check(tr.check_build(MODEL, files, record) == ARTIFACTS, "old model changed")
    first = None
    for n in (5, 50):
        folder = MODEL/tr.STEPS[n]
        summary = json.loads(tr.pinned(folder/"summary.json", SUMMARY[n]))
        receipt = tr.pinned(folder/"execution.json", summary["execution"])
        check(summary["run"] == MODEL.name and summary["physical"] is False and
              summary["synthetic"] and summary["target"] == n and
              summary["prior_five_frame_summary"] == (SUMMARY[5] if n == 50 else None) and
              receipt == dump(tr.execution(folder, ARTIFACTS, n, record, 0)), "unverified normal baseline")
        if n == 5:
            first = summary["measured_wire_sha256"]
        check(first == summary["initial_five_wire_sha256"], "inconsistent normal controls")
    return files, record


def recipe(path):
    files, record = validate_model()
    env, _, cc, inc = tr.toolchain()
    obj = MODEL/"obj"
    units = [inc/"verilated.cpp", inc/"verilated_threads.cpp", *sorted(obj.glob("*.cpp"))]
    objects = [obj/(src.stem+".o") for src in units]
    check(len(set(objects)) == len(objects) == 18 and
          set(objects+[obj/"speed48.o"]) == set(obj.glob("*.o")), "unexpected Verilated units")

    def response(paths):
        return "".join(f'"{p.as_posix()}"\n' for p in paths).encode("utf8")
    check(tr.raw(obj/"link.rsp") == response(objects+[obj/"speed48.o"]), "wrong model link order")
    driver = transform(files["speed48.cpp"])
    link = response(objects+[path/"driver.o"])
    options = [str(cc), "-std=c++17", "-Wno-attributes", "-O2", "-I"+obj.as_posix(),
               "-I"+inc.as_posix(), "-I"+(inc/"vltstd").as_posix()]
    commands = [options+["-c", "driver.cpp", "-o", "driver.o"],
                options+["@link.rsp", "-lpsapi", "-o", "fault.exe"]]
    sources = {"driver.cpp": driver, "link.rsp": link}
    metadata = dict(test="speed48_pin_faults_v1", mode="frozen_objects_new_driver", synthetic=True,
                    physical=False, board_pass=None, parent=PARENT, pin_model=MODEL.name,
                    artifacts=ARTIFACTS, summaries=SUMMARY, source_sha=sha(dump(record)),
                    driver_source=tr.digest(tr.HERE/"speed48_fault_driver.py"),
                    runner=tr.digest(Path(__file__).resolve()), stimulus=record["stimulus"],
                    reused_objects={f.name: tr.digest(f) for f in objects}, commands=commands,
                    generated={k:sha(v) for k, v in sources.items()})
    return env, record, sources, metadata


def check_build(path, sources, metadata):
    check(path.resolve(strict=True) == path and tr.raw(path/"input.json") == dump(metadata)
          and all(tr.raw(path/name) == data for name, data in sources.items()), "fault recipe changed")
    names = ["input.json", "compile.log", "link.log", "driver.o", "fault.exe"]
    return dump({name: tr.digest(path/name) for name in names})


def build(path):
    env, _, sources, metadata = recipe(path)
    path.mkdir()
    for k, data in sources.items():
        create(path/k, data)
    create(path/"input.json", dump(metadata))
    for log, cmd in zip(("compile.log", "link.log"), metadata["commands"], strict=True):
        with (path/log).open("xb") as stream:
            result = subprocess.run(cmd, cwd=path, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                    timeout=600, creationflags=subprocess.CREATE_NO_WINDOW |
                                    subprocess.IDLE_PRIORITY_CLASS)
        check(result.returncode == 0, "compiler failed, see "+str(path/log))
    check(metadata == recipe(path)[3], "model changed during compile")
    receipt = check_build(path, sources, metadata)
    create(path/"artifacts.json", receipt)
    print("Built synthetic only", path.name, sha(receipt), flush=True)


def audited(path):
    env, record, sources, metadata = recipe(path)
    receipt = check_build(path, sources, metadata)
    check(receipt == tr.raw(path/"artifacts.json"), "fault binary or build manifest changed")
    return env, record, sha(receipt)


def args_for(case):
    return ["-104", "5", "71", *map(str, CASES[case])]


def execution(folder, identity, record, code):
    return dump(dict(case=folder.name, args=args_for(folder.name), synthetic=True, physical=False,
                     parent_artifacts=ARTIFACTS, artifacts=identity, exit=code, stimulus=record["stimulus"],
                     trace=tr.digest(folder/"trace.txt"), wire=tr.digest(folder/"packets.bin")))


def launch(path, case, env, record, identity):
    from board19_pins import pins
    stimulus = pins.stimuli()
    check(len(stimulus) == 5*640*480*2 and sha(stimulus) == record["stimulus"], "changed synthetic feed")
    folder = path/case
    folder.mkdir()
    with (folder/"packets.bin").open("xb") as out, (folder/"trace.txt").open("xb") as trace:
        result = subprocess.run([path/"fault.exe", *args_for(case)], cwd=folder, input=stimulus,
                                env=env, stdout=out, stderr=trace, timeout=10800,
                                creationflags=subprocess.CREATE_NO_WINDOW | subprocess.IDLE_PRIORITY_CLASS)
    create(folder/"execution.json", execution(folder, identity, record, result.returncode))
    check(result.returncode == 0, "simulation failed, see "+str(folder/"trace.txt"))


def verify(path, case, record, identity, save):
    folder = path/case
    check(folder.resolve(strict=True) == folder, "indirect case")
    receipt = tr.raw(folder/"execution.json")
    check(receipt == execution(folder, identity, record, 0), "missing or changed fault run")
    result = audit.inspect(folder, case, record)
    if case == "reset":
        # Same 5 clock phases after deassertion, genuinely the same DUT instance.
        normal = MODEL/tr.STEPS[5]
        trace = tr.raw(folder/"trace.txt")
        check(trace.startswith(b"RESET ") and trace.split(b"\n", 1)[1] == tr.raw(normal/"trace.txt") and
              tr.digest(folder/"packets.bin") == tr.digest(normal/"packets.bin"),
              "reset did not restore identical normal trace and all wire bytes")
        result["reset_normal_byte_exact"] = True
    check(receipt == execution(folder, identity, record, 0) and audited(path)[2] == identity,
          "artifact drift during replay")
    result.update(run=path.name, mode="digital_pin_fault", synthetic=True, physical=False,
                  board_pass=None, source=ARTIFACTS, execution=sha(receipt),
                  checker=tr.digest(Path(audit.__file__).resolve()))
    report = dump(result)
    if save:
        create(folder/"summary.json", report)
    check(tr.raw(folder/"summary.json") == report, "summary changed")
    print(report.decode("ascii"), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    for option in ("build", "run", "verify"):
        mode.add_argument("--"+option, metavar="NAME")
    parser.add_argument("--case", choices=tuple(CASES))
    opts = parser.parse_args()
    if opts.run and not opts.case or opts.case and not (opts.run or opts.verify):
        parser.error("--run requires a single --case, only --verify can also use --case")
    name = opts.build or opts.run or opts.verify
    if not name:
        print(dump(dict(plan_only=True, model=MODEL.name, cases=CASES, board_pass=None,
                        hardware=False, post_successes=5)).decode("ascii"))
        return
    check(os.name == "nt", "requires the frozen Windows build")
    path = destination(name)
    if opts.build:
        build(path)
        return
    env, record, identity = audited(path)
    if opts.run:
        launch(path, opts.case, env, record, identity)
    for case in ([opts.case] if opts.case else CASES):
        verify(path, case, record, identity, bool(opts.run))


if __name__ == "__main__":
    main()
