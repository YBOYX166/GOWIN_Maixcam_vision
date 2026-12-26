"""Build an isolated, simulation-only speed48 Verilator model, or audit its outputs.

No arguments means --plan. Never stage a board project or execute PDS.
--build NAME, --five NAME, --fifty NAME, --verify NAME are separate operations.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import speed48_source as src

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / ".sim_out" / "v19"
PINS = OUT / ("board19_osr3_pins_" + src.PARENT[5:])
TRIAL = "9da6d07af80a4d15493de2eb5aeba4d3192812ae208c5e84b1fa2f8136ad56d7"
PACKETS = "5c4eb688514280eea22277049fdd46e21f2e809488681d38964fc62886ba65f4"
TOP = "tb_dvp_v11"
CLOCKS = (616000, 133056, 224000, 185625)
WARM, GUARD, WAIT = 4, 3, 6800
STEPS = {5: "five", 50: "fifty"}
FLAGS = ("-DSPEED48_DIGITAL_ONLY",)
check, sha, edit = src._check, src.sha, src._one


def raw(f):
    check(f.resolve(strict=True) == f and f.is_file(), "indirect input " + f.name)
    return f.read_bytes()


def digest(f):
    check(f.resolve(strict=True) == f and f.is_file(), "indirect file " + f.name)
    h = hashlib.sha256()
    with f.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 19), b""):
            h.update(chunk)
    return h.hexdigest()


def pinned(f, expected):
    body = raw(f)
    check(sha(body) == expected, "unexpected fixture " + f.name)
    return body


def dump(data):
    return json.dumps(data, sort_keys=True, indent=2, allow_nan=False).encode("ascii")


def create(f, data):
    check(f.resolve() == f, "indirect output " + f.name)
    with f.open("xb") as fp:
        fp.write(data)


def run_path(name):
    check(re.fullmatch(r"speed48_trace_[0-9]{8}_[A-Za-z0-9]{1,16}", name), "use speed48_trace_YYYYMMDD_id")
    path = OUT / name
    check(path.resolve() == path, "indirect run directory")
    return path


def adapt_harness(tb, before, after):
    """Splice the exact changed board sections into the pre-existing pin fixture.

    The fixture supplies settled sensor status, as in Guard42. The extra switch
    is a test input because Verilator may strip synthesis translate_off text.
    The board top, ROM and generator/build files are excluded from this model.
    """
    def section(body, start, stop):
        check(body.count(start) == body.count(stop) == 1, "ambiguous top boundaries")
        return body[body.index(start):body.index(stop, body.index(start))].rstrip()

    first = b"    pair_timestamp_v6 #("
    last = b"        .locked(vts_locked),.fault(vts_fault),.corrections(vts_app));"
    for board in (before, after):
        check(board.count(first) == board.count(last) == 1, "ambiguous camera section")
    def timing(board):
        return board[board.index(first):board.index(last)+len(last)]
    tb = edit(tb, timing(before), timing(after))
    start, end = b"    wire stream_ok=", b"    wire [175:0] region;"
    tb = edit(tb, section(before, start, end), section(after, start, end))
    check(src.INHIBIT in after and after.endswith(src.MONITOR), "changed digital-only board")
    tb = edit(tb, b"    output launch,abort_frame", b"    output o_rate,o_permit,\n    output launch,abort_frame")
    tb = edit(tb, b"    wire locked=1,link=1,key=1;", b"""    wire locked=1,link=1,key=1;
    wire speed48_model=1'b1,camera_startup_fault=1'b0;""")
    tb = edit(tb, b"    assign o_mono_time=mono_time;", b"""    assign o_rate=speed48_rate;
    assign o_permit=stream_ok && !pause;
    assign o_mono_time=mono_time;""")
    check(tb.count(b"contest_path_v9 engine(") == 1 and b"clk,rst,stream_ok && !pause,pair_ready," in tb
          and b"engine.outq.wp-engine.outq.rp" in tb, "incomplete engine or witness")
    return (b"`ifdef VERILATOR\n`ifdef SPEED48_DIGITAL_ONLY\n`ifndef SYNTHESIS\n" +
            tb + src.MONITOR + b"`endif\n`endif\n`endif\n")


def adapt_driver(body):
    """Retain the five-clock driver, its pin comparisons and all abort checks."""
    check(len({c*f for c, f in zip(CLOCKS, (src.SYS, src.TX, 74_250_000, src.PCLK))}) == 1,
          "inexact rational clocks")
    check(src.PERIOD == 2304 and src.PACKETS == 1067 and WAIT + 128 < (6*3792+784)*src.SYS // src.PCLK,
          "speed or waiting bound changed")
    body = edit(body, b"SYS=539000,TX=116424,PIX=196000,DVP=185625; // 14553000/27,125,74.25,78.4",
                ("SYS={},TX={},PIX={},DVP={};".format(*CLOCKS)).encode())
    body = edit(body, b"constexpr unsigned WARM=3;", f"constexpr unsigned WARM={WARM};".encode())
    body = edit(body, b"const unsigned count=unsigned(std::atoi(argv[2])),",
                b"const unsigned measured=unsigned(std::atoi(argv[2])),count=measured+" +
                str(GUARD).encode() + b",")
    body = edit(body, b"count>=2&&count==50&&phase<15000&&std::abs(skew)<500&&fault<=WARM+count",
                b"(measured==5||measured==50)&&phase==71&&skew==-104&&!fault&&!damage_row")
    # Five distinct scene buffers are sufficient. Repeat only the stimulus,
    # never a computed pixel, output ID, terminal or HDMI update.
    for old, new in ((b"data(2*N*count)", b"data(2*N*5)"),
                     (b"expected(count*N)", b"expected(5*N)"),
                     (b"i<count*N", b"i<5*N"),
                     (b"(frame-WARM)*N+k", b"((frame-WARM)%5)*N+k"),
                     (b"current*N+accepted", b"(current%5)*N+accepted"),
                     (b"current*N+seen", b"(current%5)*N+seen"),
                     (b"const unsigned target=count-unsigned(damage);", b"const unsigned target=measured;"),
                     (b"if(gap<2592u)", b"if(gap<2304u)"),
                     (b"run_wait<7830", f"run_wait<{WAIT}".encode()),
                     (b"done==target&&packets>=target*1067&&video.fields>=after+2",
                      b"done>=target&&packets>=done*1067&&!active&&video.fields>=after+2"),
                     (b"!active && done==target&&d.o_ok", b"!active && done>=target&&done<count&&d.o_ok"),
                     (b"packets<=firstInvalid+(damage?1066:0)", b"packets<firstInvalid+1067"),
                     (b"video.fields>=done&&fflush", b"video.fields>=target&&video.fields>=after+2&&fflush")):
        body = edit(body, old, new)
    body = edit(body, b"            // ABORT is a deliberate", br"""            if(d.o_pair_ready){
                std::fprintf(stderr,"LOCK %u %u %u %u\n",d.o_pair_id,unsigned(d.o_rate),
                             unsigned(d.o_permit),unsigned(d.o_corrections));
            }
            if(d.launch)need(d.o_rate&&d.o_vts_locked&&d.o_permit,"unexpected admission");
            // ABORT is a deliberate""")
    check(b"LINE=3792,PERIOD=LINE*492;" in body and b"context.threads(1)" in body and
          b"if(done==target)after=video.fields;" in body, "wrong DVP or drain witness")
    return body


def fixture():
    parent, panel = src.load_verified()
    trial = json.loads(pinned(PINS / "trial.json", TRIAL))
    proof = json.loads(pinned(PINS / "packets.json", PACKETS))
    inputs = json.loads(pinned(OUT / ("board19_osr3_receipts_" + src.PARENT[5:]) / "inputs.json",
                               src.PARENT_INPUTS))
    check(trial["assembly"] == proof["assembly"] == src.ASSEMBLY and
          trial["run"] == proof["run"] == src.PARENT and proof["trial"] == TRIAL and
          inputs["packets"] == PACKETS and trial["synthetic"] and not trial["physical"] and
          trial["long_args"] == ["-104", "50", "71", "0", "0"] and
          proof["continuous"] == 50 and proof["tests"][0]["case"] == 0, "wrong digital reference")
    golden = proof["tests"][0]
    check(digest(PINS / "0/packets.bin") == golden["wire"] and
          digest(PINS / "0/trace.txt") == golden["trace"], "missing 5-scene golden")
    speed = src.transform(parent)
    files = {n: body for n, body in speed.items() if n.endswith((".v", ".vh", ".hex"))
             and n not in (src.BOARD, src.ROM, src.INIT)}
    refs = trial["input_files"]
    check(all(sha(parent[n]) == refs[n] for n in files), "pin and project sources differ")
    tb = TOP + ".v"
    files[tb] = adapt_harness(pinned(PINS / "src" / tb, refs[tb]), parent[src.BOARD], speed[src.BOARD])
    files["speed48.cpp"] = adapt_driver(pinned(PINS / "src/stream.cpp", refs["stream.cpp"]))
    check(sum(k.endswith(".v") for k in files) == 59 and files[src.PATH] != parent[src.PATH],
          "incomplete pin model")
    scripts = [Path(__file__).resolve(), HERE / "speed48_trace_check.py", HERE / "speed48_source.py",
               HERE / "board19_osr3_packets.py", HERE / "board19_steady.py", HERE / "board19_packets.py",
               HERE / "board19_pacing.py", HERE / "board19_osr3_stage.py", HERE / "board19_pins.py"]
    record = dict(experiment="speed48_trace_bank42_v2", synthetic=True, physical=False, board_top=False,
                  parent=src.PARENT, parent_assembly=src.ASSEMBLY, parent_trial=TRIAL,
                  parent_packets=PACKETS, parent_golden=golden["wire"], golden_trace=golden["trace"],
                  synthetic_map=src.digest(speed), synthetic_panel=sha(src.constraints(panel)),
                  inputs={n: sha(v) for n, v in files.items()},
                  scripts={p.name: digest(p) for p in scripts}, stimulus=trial["stimulus"],
                  flags=[*trial["flags"], *FLAGS], nominal=src.budget(), periods=list(CLOCKS),
                  warmup=WARM, extra_stimuli=GUARD, max_wait_exclusive=WAIT)
    return files, record


def toolchain():
    # Verify only digital tools. Do not invoke a PDS discovery or synth command.
    import board19_osr3_stage as stage
    oss, mingw = stage.OSS, stage.MINGW
    vroot = oss / "share/verilator"
    inc = vroot / "include"
    tools = [Path(sys.executable).resolve(), oss / "bin/verilator_bin.exe",
             *(mingw / f for f in ("g++.exe", "as.exe", "ld.exe")),
             *(inc / f for f in ("verilated.h", "verilated.cpp", "verilated_threads.cpp"))]
    pinned_tools = json.loads(pinned(OUT / src.PARENT / "tools.json", src.TOOLS))["digests"]
    check(all(digest(f) == pinned_tools[f.name] for f in tools), "changed digital toolchain")
    env = dict(os.environ, PATH=os.pathsep.join([str(mingw), str(oss / "bin"), os.environ["PATH"]]),
               VERILATOR_ROOT=vroot.as_posix())
    return env, tools[1], tools[2], inc


def artifacts(root):
    obj = root / "obj"
    check(obj.resolve(strict=True) == obj, "indirect model artifacts")
    paths = [root / n for n in ("model.json", "verilate.log", "compile.log", "link.log")]
    units = sorted(p for p in obj.iterdir() if p.suffix in (".cpp", ".h", ".o", ".rsp"))
    check(len(units) >= 10 and all(p.with_suffix(".o").is_file() for p in units if p.suffix == ".cpp")
          and (obj / "speed48.o").is_file(), "missing compiler output")
    return {p.relative_to(root).as_posix(): digest(p) for p in [*paths, *units, obj / "speed48.exe"]}


def check_build(root, files, record):
    check(raw(root / "model.json") == dump(record), "wrong model manifest")
    base = root / "src"
    check(base.resolve(strict=True) == base and {f.name for f in base.iterdir()} == set(files)
          and all(raw(base / n) == data for n, data in files.items()), "fixture changed")
    saved = raw(root / "artifacts.json")
    check(saved == dump(artifacts(root)), "compiled model drift")
    return sha(saved)


def build(root, files, record):
    from board19_pins import command
    env, verilator, cc, inc = toolchain()
    root.mkdir()
    base, obj = root / "src", root / "obj"
    base.mkdir()
    obj.mkdir()
    for n, value in files.items():
        create(base / n, value)
    create(root / "model.json", dump(record))
    command([verilator, "--cc", "--Mdir", obj.as_posix(), "--top-module", TOP, *record["flags"],
             *(p.as_posix() for p in sorted(base.glob("*.v")))], base, env, root / "verilate.log")
    sources = [inc / "verilated.cpp", inc / "verilated_threads.cpp",
               *sorted(obj.glob("*.cpp")), base / "speed48.cpp"]
    check(len(sources) >= 5 and len({p.stem for p in sources}) == len(sources), "wrong Verilator units")
    options = [cc, "-std=c++17", "-Wno-attributes", "-O2", "-I" + obj.as_posix(),
               "-I" + inc.as_posix(), "-I" + (inc / "vltstd").as_posix()]
    # One compiler invocation with sequential translation and no parallel make.
    for mode, paths in (("compile", sources), ("link", [obj / (p.stem + ".o") for p in sources])):
        rsp = mode + ".rsp"
        create(obj / rsp, "".join(f'"{p.as_posix()}"\n' for p in paths).encode("utf8"))
        args = ["-c", "@" + rsp] if mode == "compile" else ["@" + rsp, "-lpsapi", "-o", "speed48.exe"]
        command([*options, *args], obj, env, root / (mode + ".log"))
    create(root / "artifacts.json", dump(artifacts(root)))
    return check_build(root, files, record)


def execution(path, identity, n, record, code):
    return dict(artifacts=identity, frames=n, synthetic=True, physical=False,
                args=["-104", str(n), "71", "0", "0"], stimulus=record["stimulus"], exit=code,
                wire=digest(path / "packets.bin"), trace=digest(path / "trace.txt"))


def launch(root, identity, n, record):
    from board19_pins import pins
    check(n in STEPS, "invalid length")
    env, *_ = toolchain()
    stimulus = pins.stimuli()
    check(len(stimulus) == 5*640*480*2 and sha(stimulus) == record["stimulus"], "changed synthetic input")
    dst = root / STEPS[n]
    dst.mkdir()
    with (dst / "packets.bin").open("xb") as out, (dst / "trace.txt").open("xb") as trace:
        run = subprocess.run([root / "obj/speed48.exe", "-104", str(n), "71", "0", "0"],
                             input=stimulus, stdout=out, stderr=trace, cwd=root, env=env,
                             timeout=10800, creationflags=subprocess.CREATE_NO_WINDOW | subprocess.IDLE_PRIORITY_CLASS)
    create(dst / "execution.json", dump(execution(dst, identity, n, record, run.returncode)))
    check(not run.returncode, "simulation failed, inspect " + str(dst / "trace.txt"))


def verify(root, identity, n, record, before, save):
    import speed48_trace_check as audit
    path = root / STEPS[n]
    check(path.resolve(strict=True) == path, "indirect result")
    receipt = raw(path / "execution.json")
    check(receipt == dump(execution(path, identity, n, record, 0)), "wrong execution proof")
    summary = audit.inspect(path, n, record, PINS)
    check(receipt == dump(execution(path, identity, n, record, 0)), "results changed during audit")
    if n == 50:
        prior = pinned(root / STEPS[5] / "summary.json", before)
        check(json.loads(prior)["measured_wire_sha256"] == summary["initial_five_wire_sha256"],
              "first five complete wire frames differ from the short run")
    summary.update(run=root.name, physical=False, synthetic=True, board_pass=None,
                   prior_five_frame_summary=before, execution=sha(receipt))
    report = dump(summary)
    if save:
        create(path / "summary.json", report)
    check(raw(path / "summary.json") == report, "changed measurement or proof")
    print(report.decode("ascii"), flush=True)
    return sha(report)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true")
    for action in ("build", "five", "fifty", "verify"):
        mode.add_argument("--" + action, metavar="NAME")
    args = p.parse_args()
    files, record = fixture()
    name = args.build or args.five or args.fifty or args.verify
    if not name:
        print(json.dumps(dict(plan_only=True, synthetic=True, hardware=False, warmup=WARM, guard=GUARD,
                              source_files=len(files), plan=sha(dump(record)),
                              output_bands=[5, 50], periods=list(CLOCKS), nominal=src.budget()), indent=2))
        return
    root = run_path(name)
    if args.build:
        print("Digital artifacts", build(root, files, record))
        return
    identity = check_build(root, files, record)
    if args.five:
        launch(root, identity, 5, record)
        check(check_build(root, files, record) == identity, "model changed during short run")
    first = verify(root, identity, 5, record, None, bool(args.five))
    if args.fifty:
        # Only a freshly re-audited, full five-frame witness can enter this branch.
        launch(root, identity, 50, record)
        check(check_build(root, files, record) == identity, "model changed during long run")
    if args.fifty or args.verify:
        verify(root, identity, 50, record, first, bool(args.fifty))


if __name__ == "__main__":
    main()
