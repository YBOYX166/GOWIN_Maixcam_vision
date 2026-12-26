"""Guard42 gain handshake experiment. Synthetic clocks, no physical I/O."""
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT/".sim_out/v19"
PROJECT = OUT/"osr2_guard42_20261226_124022_957014_s1"
SRC = PROJECT/"src"
RTL = ROOT/"hardware/pds_board_vga64/contest_v19/dim_gain_v19.v"
TB = HERE/"dim_gain_tb.sv"
FAULTS = HERE/"dim_gain_fault_tb.sv"
BASE = HERE.parent/"v10_verify/tb_camera_sccb_v10.sv"
PEER = HERE/"tb_osr2_clock_peer.svh"
CTRL = SRC/"ov5640_dual_init_sync.v"
ENGINE = SRC/"contest_path_v9.v"
ROM = SRC/"ov5640_init_rom_v4.v"
MASTER = SRC/"i2c_master.v"
HIGHLIGHT = SRC/"highlight_v11.v"
ASSEMBLY = PROJECT/"assembly.json"
PIN = {
    BASE: "f6e18bcfb8af3ad14724abbce228ac7a30f17d1c18e4908e42abeee61f5a55d0",
    PEER: "62167a417729475eb1ccca51d637247f7e028b9cac37959375bda8206cc570ac",
    ASSEMBLY: "cffb0120a42643ccef93c395a5f4c17a9ac8c238f5483487fdf069bfa3e311a6",
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def raw(path):
    check(path.is_file() and path.resolve() == path, "indirect input")
    return path.read_bytes()


def sources():
    for p, expected in PIN.items():
        check(sha(raw(p)) == expected, "changed source "+p.name)
    hdl = json.loads(raw(ASSEMBLY))["hdl"]
    for p in (CTRL, ENGINE, ROM, MASTER, HIGHLIGHT):
        check(sha(raw(p)) == hdl[p.name], "sealed RTL mismatch "+p.name)
    check(RTL.name not in hdl, "gain prototype must not be installed")
    return {p.name: sha(raw(p)) for p in (
        RTL, TB, FAULTS, Path(__file__).resolve(), *PIN, CTRL, ENGINE, ROM, MASTER, HIGHLIGHT)}


def change(data, a, b):
    check(data.count(a) == 1, "changed fixture anchor "+a[:50].decode("ascii"))
    return data.replace(a, b)


def fixture():
    # Reuse the pin-level master/peer, clock guard and Group-0 shadow store.
    v = raw(BASE).split(b"module tb_camera_sccb_v10;", 1)[1].split(b"    task issue(", 1)[0]
    v = change(v, b".ae_locked(locked)", b".startup_fault(boot_fault),.ae_locked(locked)")
    v = change(v, b".ev_apply(apply),.ev_e(ne),.ev_g(ng)",
               b".ev_apply(issue_gain),.ev_e(cmd_e),.ev_g(cmd_g)")
    anchor = b"    function integer slot(input [15:0] sub);"
    v = change(v, anchor, raw(PEER)+b"\n"+anchor)
    v = change(v, b"            k=slot(sub);\n            if(sub==",
               b"            startup_write(bus,sub,value);\n            k=slot(sub);\n            if(sub==")
    v = change(v, b"else if(sub==16'h300b)tx=8'h40;", b"""else if(sub==16'h300b)tx=8'h40;
                            else if(sub>=16'h3000 && sub<16'h3200)startup_read(bus,sub,tx);""")
    v = change(v, b"if(k==4 && bus==2 && bad)tx=tx^1;",
               b"if(k==3 && bus==victim && bad)tx=tx^1;")
    v = change(v, b"rst=0;wait(done);@(negedge clk);",
               b"clear_test();rst=0;wait(done);@(negedge clk);accepted_start();")
    meter = raw(ENGINE)
    meter = meter[meter.index(b"module exposure_meter_v10"):].split(b"endmodule", 1)[0]+b"endmodule\n"
    meter = change(meter, b"MAX_GAIN=10'd248", b"MAX_GAIN=10'd372")
    alternative = change(raw(CTRL), b"ev_g>=16 && ev_g<=248", b"ev_g>=16 && ev_g<=372")
    seq = re.findall(rb"9'd(\d+): data <= 24'h([0-9A-Fa-f]{6});", raw(ROM))
    check([int(i) for i, _ in seq] == list(range(260)), "unexpected ROM")
    return {"peer.vh": v, "meter.v": meter, "alternative.v": alternative,
            "expected.hex": b"".join(w+b"\n" for _, w in seq)}


def run():
    before = sources()
    files = fixture()
    check(OUT.is_dir() and OUT.resolve() == OUT, "unexpected output root")
    d = OUT/("dim_gain_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    d.mkdir()
    check(d.resolve().parent == OUT, "indirect output")
    env = dict(os.environ, TMP=str(d), TEMP=str(d), TMPDIR=str(d))
    suite = os.getenv("PG200_OSS", "D:/cerc01/oss-cad-suite" if os.name == "nt" else "")
    if suite:
        env["PATH"] = os.pathsep.join((str(Path(suite)/"bin"), str(Path(suite)/"lib"), env["PATH"]))
    programs = {n: shutil.which(n, path=env["PATH"]) for n in ("iverilog", "vvp")}
    check(all(programs.values()), "Icarus unavailable")
    def invoke(tool, *args):
        creation = (subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS) if os.name == "nt" else 0
        r = subprocess.run([programs[tool], *args], cwd=d, env=env, timeout=180,
                           text=True, capture_output=True, creationflags=creation)
        check(r.returncode == 0 and not r.stderr.strip(), (r.stdout+r.stderr)[-1400:])
        return r.stdout
    def trial(top, *args):
        out = invoke("iverilog", "-g2012", "-Wall", "-Wno-timescale",
                     "-s", top, "-o", "test.vvp", *args, RTL)
        check(not out.strip(), out[-500:])
        return [s for s in invoke("vvp", "test.vvp").splitlines() if "$finish" not in s]
    try:
        for name, payload in files.items():
            with (d/name).open("xb") as stream:
                stream.write(payload)
        events = {"faults": trial(FAULTS.stem, FAULTS)}
        check(events["faults"] == ["FAULTS 12"], "fault coverage")
        print("PASS 12 handshake cases", flush=True)
        for expanded in (0, 1):
            mode = "optional372" if expanded else "original248"
            controller = "alternative.v" if expanded else CTRL
            events[mode] = trial(TB.stem, f"-Pdim_gain_tb.EXTENDED={expanded}",
                                 TB, controller, MASTER, ROM, HIGHLIGHT, "meter.v")
            check(events[mode][0] == "START legacy=0 nominal=784,784 readback=14,14 release=2",
                  "startup drift")
            expected = (["PAIR 1 372 15680 0", "PAIR 2 279 15680 27", "PAIR 3 209 15680 54",
                         "MISMATCH 2 350a 2 4 3 3"] if expanded else ["LEGACY 1 0 0 0 248"])
            check(events[mode][1:] == expected, str(events[mode]))
            print("PASS", mode, *expected, flush=True)
        check(before == sources(), "source changed during test")
        result = dict(synthetic=True, installed=False, sensor_tested=False, accelerated=True,
                      baseline=PROJECT.name, sources=before, events=events,
                      derived={k: sha(v) for k,v in files.items()},
                      tools={k: sha(Path(v).read_bytes()) for k,v in programs.items()})
        with (d/"report.json").open("x", encoding="ascii", newline="\n") as stream:
            json.dump(result, stream, indent=2, sort_keys=True)
            stream.write("\n")
        check(json.loads(raw(d/"report.json")) == result, "report mismatch")
        print("PASS", d.name)
    finally:
        for name in (*files, "test.vvp"):
            p = d/name
            check(p.resolve().parent == d, "unsafe cleanup")
            p.unlink(missing_ok=True)
        if not any(d.iterdir()):
            d.rmdir()


if __name__ == "__main__":
    run()
