"""Offline Dim42 pin simulation and read-only evidence replay. No hardware APIs."""
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

if __package__:
    from . import dim42_source as source
else:
    import dim42_source as source

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / ".sim_out/v19"
PROJECT = OUT / source.PARENT
SRC = PROJECT / "src"
TB = HERE / "dim42_sccb_tb.sv"
BASE = HERE.parent / "v10_verify/tb_camera_sccb_v10.sv"
CLOCK = HERE / "tb_osr2_clock_peer.svh"
ASSEMBLY = PROJECT / "assembly.json"
PIN = {
    BASE: "f6e18bcfb8af3ad14724abbce228ac7a30f17d1c18e4908e42abeee61f5a55d0",
    CLOCK: "62167a417729475eb1ccca51d637247f7e028b9cac37959375bda8206cc570ac",
    ASSEMBLY: "cffb0120a42643ccef93c395a5f4c17a9ac8c238f5483487fdf069bfa3e311a6",
}
CANDIDATE = "242e0fc063f8b929315366457cdc7afb61494673712675e5859744b9cf0cede0"
HDL = ("i2c_master.v", "ov5640_init_rom_v4.v", "highlight_v11.v", "pair_timestamp_v6.v",
       "vts_servo_fine_v9.v", "pair_boundary_v9.v", "line_pair_v9.v")
TESTS = ("legacy", "candidate", "rb_left", "rb_right", "transient", "shutter",
         "mode", "flip", "nak", "timeout", "vts")


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def raw(p):
    check(p.is_file() and p.resolve() == p, "missing or indirect " + p.name)
    return p.read_bytes()


def inventory():
    for p, expected in PIN.items():
        check(sha(raw(p)) == expected, "changed input " + p.name)
    hdl = json.loads(raw(ASSEMBLY))["hdl"]
    check(len(hdl) == 67 and {p.name for p in SRC.iterdir()} == set(hdl),
          "unexpected baseline files")
    base = {n: raw(SRC / n) for n in hdl}
    check(source.hashes(base) == hdl, "baseline hash mismatch")
    candidate = source.transform(base)
    check(source.digest(candidate) == CANDIDATE, "different Dim42 source")
    check(source.hashes(base) == hdl, "in-place change")
    artifacts = {p.name: sha(raw(p)) for p in
                 (Path(__file__).resolve(), Path(source.__file__).resolve(), TB, *PIN)}
    return base, candidate, artifacts


def change(b, old, new):
    check(b.count(old) == 1, "unexpected fixture anchor " + str(old[:60]))
    return b.replace(old, new)


def section(data, left, right):
    a = data.index(left)
    return data[a:data.index(right, a)]


def fixture(base, candidate):
    # Reuse the two open-drain slaves and guarded startup assertions.
    v = section(raw(BASE), b"    reg clk=0,rst=1;", b"    task issue(")
    v = change(v, b".ae_locked(locked)", b".startup_fault(boot_fault),.ae_locked(locked)")
    v = change(v, b".ev_apply(apply),.ev_e(ne),.ev_g(ng)",
               b".ev_apply(ctrl_apply),.ev_e(ctrl_e),.ev_g(ctrl_g)")
    v = change(v, b".vts_valid(vreq),.vts_eye(eye),.vts_value(vts)",
               b".vts_valid(vreq || vts_req),.vts_eye(vreq ? eye:vts_eye),.vts_value(vreq ? vts:vts_value)")
    v = change(v, b"phase>=1000 && phase<1040", b"phase>=offset && phase<offset+40")
    v = change(v, b"phase=(phase+1)%6001", b"phase=(phase+1)%601")
    # Begin in blanking, with both first rising edges after the common reset.
    v = change(v, b"integer phase=0;", b"integer phase=540;")
    anchor = b"    function integer slot(input [15:0] sub);"
    v = change(v, anchor, raw(CLOCK) + b"\n" + anchor)
    v = change(v, b"            k=slot(sub);\n            if(sub==",
               b"            startup_write(bus,sub,value);\n            k=slot(sub);\n            if(sub==")
    v = change(v, b"else if(sub==16'h300b)tx=8'h40;", b"""else if(sub==16'h300b)tx=8'h40;
                            else if(sub>=16'h3000 && sub<16'h3200)startup_read(bus,sub,tx);""")
    v = change(v, b"if(k==4 && bus==2 && bad)tx=tx^1;", b"""if(k<8 && launches[bus]>0 && !reject)begin
                                    if(rb_n[bus]%8!=k || vs_age[bus]<2)
                                        $fatal(1,"incomplete or early paired readback");
                                    rb_n[bus]=rb_n[bus]+1;
                                end
                                if(k==corrupt_slot && bus==victim && bad &&
                                   (scenario!=4 || !corruptions))begin
                                    tx=tx^(k==6 ? 8'h02:8'h01);
                                    corruptions=corruptions+1;
                                end""")
    v = change(v, b"rst=0;wait(done);@(negedge clk);",
               b"clear_test();rst=0;wait(done);@(negedge clk);accepted_start();")
    board = base["contest_board_v9.v"]
    gate = (section(board, b"    wire [63:0] mono_time,", b"    reg [22:0] por;") +
            section(board, b"    reg [1:0] pair_pipe;", b"    wire [175:0] region;"))
    seq = re.findall(rb"9'd(\d+): data <= 24'h([0-9A-Fa-f]{6});", base["ov5640_init_rom_v4.v"])
    check([int(i) for i, _ in seq] == list(range(260)), "unexpected ROM")
    return {"peer.vh": v, "board_gate.vh": gate,
            "expected.hex": b"".join(w + b"\n" for _, w in seq),
            **{n: candidate[n] for n in source.CHANGED}}


def expected():
    startup = "START legacy=0 nominal=784,784 readback=14,14 release=2"
    base = "BASE paired=18 uv=248 priority=1"
    def event(k, gain, retry=0):
        reads = 8 * (k + 1 + retry)
        return f"ACTIVE {k} gain={gain} exposure=15680 read={reads} retry={retry}"
    def fault(bus, address, exp, got, retries=2):
        return (f"REJECT eye={bus} reg={address} expected={exp} got={got} "
                f"retries={retries} effects=0")
    events = {
        "legacy": [base, event(1, 186), event(2, 248), "LEGACY ceiling=248 resume=248"],
        "candidate": [base, *(event(i, g) for i, g in enumerate((372, 248, 186, 248, 372), 1)),
                      "CANDIDATE ceiling=372 restore=248 no_intermediate=1"],
        "rb_left": [fault(1, "350a", "01", "00")],
        "rb_right": [fault(2, "350a", "01", "00")],
        "transient": [event(1, 372, 1), "TRANSIENT attempts=1 events=1 launches=3"],
        "shutter": [fault(2, "3501", "3d", "3c")],
        "mode": [fault(2, "3503", "03", "02")],
        "flip": [fault(2, "3820", "06", "04", 0)],
        "nak": ["NACK eye=2 effects=0"],
        "timeout": ["TIMEOUT eye=2 effects=0"],
        "vts": [event(1, 372), "VTS eye=1 reg=380f effects=1"],
    }
    check(tuple(events) == TESTS, "scenario coverage")
    return {k: [startup, *rows] for k, rows in events.items()}


def programs():
    env = dict(os.environ)
    suite = os.getenv("PG200_OSS", "D:/cerc01/oss-cad-suite" if os.name == "nt" else "")
    if suite:
        env["PATH"] = os.pathsep.join((str(Path(suite)/"bin"), str(Path(suite)/"lib"), env["PATH"]))
    tools = {n: shutil.which(n, path=env["PATH"]) for n in ("iverilog", "vvp")}
    check(all(tools.values()), "Icarus unavailable")
    return tools, env


def evidence(files=None):
    base, candidate, artifacts = inventory()
    if files is not None:
        check(source.digest(files) == CANDIDATE and candidate == files, "candidate differs from pin test")
    products = fixture(base, candidate)
    tools, _ = programs()
    return dict(version=source.VERSION, passed=True, synthetic=True, accelerated=True,
                hardware=False, baseline=source.PARENT, baseline_digest=source.PARENT_DIGEST,
                candidate_digest=CANDIDATE, sources=source.hashes(candidate), inputs=artifacts,
                derived=source.hashes(products), tests=expected(),
                tools={k: sha(Path(v).read_bytes()) for k, v in tools.items()})


def encode(report):
    return (json.dumps(report, indent=2, sort_keys=True) + "\n").encode("ascii")


def inspect(d: Path, files: dict[str, bytes] | None = None) -> dict:
    """Read-only validation against sealed source, current tools, fixture and exact event logs."""
    d = Path(d).absolute()
    check(d.is_dir() and d.resolve() == d, "indirect proof directory")
    result = evidence(files)
    check(raw(d/"report.json") == encode(result), "source, tool, event or manifest drift")
    for name, rows in result["tests"].items():
        check(raw(d/(name+".log")) == ("\n".join(rows)+"\n").encode("ascii"),
              "unexpected scenario log " + name)
    return result


def run(cases=TESTS):
    base, candidate, _ = inventory()
    before = evidence(candidate)
    derived = fixture(base, candidate)
    check(OUT.is_dir() and OUT.resolve() == OUT, "unexpected output root")
    d = OUT / ("dim42_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    d.mkdir()
    check(d.resolve().parent == OUT, "indirect output")
    tools, env = programs()
    env.update(TMP=str(d), TEMP=str(d), TMPDIR=str(d))
    print("RUN", d.name, flush=True)
    def invoke(tool, *args):
        flags = (subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS) if os.name == "nt" else 0
        r = subprocess.run([tools[tool], *args], cwd=d, env=env, timeout=150,
                           text=True, capture_output=True, creationflags=flags)
        check(r.returncode == 0 and not r.stderr.strip(), (r.stdout+r.stderr)[-1800:])
        return r.stdout
    def store(name, payload):
        with (d/name).open("xb") as stream:
            stream.write(payload)
    try:
        for name, payload in derived.items():
            store(name, payload)
        built = None
        for name in cases:
            num = TESTS.index(name)
            option = int(num != 0)
            if built != option:
                rtl = d if option else SRC
                log = invoke("iverilog", "-g2012", "-Wall", "-Wno-timescale", "-I", SRC, "-s", TB.stem,
                             f"-P{TB.stem}.CANDIDATE={option}", "-o", "test.vvp", TB,
                             *(rtl/n for n in source.CHANGED), *(SRC/n for n in HDL))
                check(not log.strip(), log[-900:])
                built = option
            result = invoke("vvp", "test.vvp", f"+CASE={num}")
            rows = [s for s in result.splitlines() if "$finish" not in s]
            store(name+".log", ("\n".join(rows)+"\n").encode("ascii"))
            check(rows == before["tests"][name], "unexpected " + name + " " + str(rows))
            print("PASS", name, rows[-1], flush=True)
        if cases == TESTS:
            check(before == evidence(candidate), "inputs changed during pin tests")
            store("report.json", encode(before))
            inspect(d, candidate)
            print("VERIFIED", d.name, sha(raw(d/"report.json")), flush=True)
    finally:
        for name in (*derived, "test.vvp"):
            p = d / name
            check(p.resolve().parent == d, "unsafe temporary path")
            p.unlink(missing_ok=True)
        if not any(d.iterdir()):
            d.rmdir()
    return d


if __name__ == "__main__":
    run()
