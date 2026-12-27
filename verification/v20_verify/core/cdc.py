"""Inspect the actual synchronizer stages in the PDS digital fixture netlist.

Specifically checks the pointer, release, timestamp and link chains. This
does not establish skew, metastability MTBF, I/O delays or RAM semantics.
"""
import argparse
import json
import re
from collections import Counter
from chain import DUT, OUT, require, verify_stage, write
from timing import checksum


def relevant(net):
    """Read only a handful of modules, independent of matching netlist size."""
    modules = {}
    with net.open("rb") as f:
        for line in f:
            if not line.startswith(b"module "):
                continue
            name = line.split()[1].decode("ascii")
            if not re.fullmatch(
                    r"hd_dvp_rows_v20(?:_unq\d+)?|pair_timestamp_v6|osh4_stream_v20|hd_timing_v20",
                    name):
                continue
            lines = []
            for row in f:
                if row.startswith(b"endmodule"):
                    break
                lines.append(row)
            require(name not in modules and lines, "duplicate or empty module "+name)
            modules[name] = b"".join(lines).decode("utf8", errors="replace")
    require(len(modules) == 5, "expected two row stores, pair timer, OSH4 and top")
    return modules


class Check:
    def __init__(self, body):
        self.cells = {}
        for kind, key, raw in re.findall(
                r"^\s+GTP_DFF(\w*)\s+#\([^\n]*?\)\s+\\?(\S+)\s+\(([^;]+)\);",
                body, re.M):
            require(key not in self.cells, "duplicate DFF "+key)
            pins = re.findall(r"\.(\w+)\s*\(([^)]+)\)", raw)
            require(len(pins) == len(dict(pins)), "multiple connections")
            self.cells[key] = (kind, dict(pins))
        # Any other primitive pin using a first-stage wire is an error.
        self.refs = Counter(re.findall(r"\.(?:\w+)\s*\((\w+\[\d+\])\)", body))

    def dff(self, name, data, clk, reset, pin="R", first=False):
        wanted = dict(Q=name, CLK=clk, D=data)
        wanted[pin] = reset
        require(self.cells.get(name) == ("_"+pin, wanted), f"wrong {name} {self.cells.get(name)}")
        if first:
            require(self.refs[name] == 2, "early stage use "+name)

    def chain(self, stem, source, clk, reset, pin="R"):
        for i in range(3):
            name = f"{stem}[{i}]"
            self.dff(name, source, clk, reset, pin, i == 0)
            source = name

    def gray(self, bits, writer, reader):
        for direction, src, dst in (("w", writer, reader), ("r", reader, writer)):
            for bank in ("g", "s1", "s2"):
                expected = {f"{direction}{bank}[{i}]" for i in range(bits)}
                require({c for c in self.cells if c.startswith(direction+bank+"[")} == expected,
                        "Gray pointer width")
            for i in range(bits):
                origin = f"{direction}g[{i}]"
                kind, ports = self.cells[origin]
                require(kind in ("_RE", "_R") and ports["Q"] == origin
                        and ports["CLK"] == src[0] and ports["R"] == src[1]
                        and ports["D"] not in ("1'b0", "1'b1"), "pointer source "+origin)
                first = f"{direction}s1[{i}]"
                self.dff(first, origin, *dst, first=True)
                self.dff(f"{direction}s2[{i}]", first, *dst)


def audit(stage):
    profile = verify_stage(stage)
    vm = stage / f"prj_tasks/syn_1/synthesize/{DUT}_syn.vm"
    require(vm.resolve(strict=True) == vm, "indirect path")
    modules = relevant(vm)
    top = Check(modules[DUT])
    for name, clk in (("rr", "nt_clk"), ("tr", "nt_tx")):
        top.chain(name, "1'b0", clk, "nt_reset", "P")
    copies = 0
    for name, (kind, pins) in top.cells.items():
        if name.startswith("rr_copy"):
            require(kind == "_P" and pins["D"] == "rr[1]" and pins["P"] == "nt_reset"
                    and pins["CLK"] == "nt_clk", "unsafe release replica")
            copies += 1
    pair = Check(modules["pair_timestamp_v6"])
    seen = set()
    for name, body in modules.items():
        if not name.startswith("hd_dvp_rows_v20"):
            continue
        eye = Check(body)
        kind, toggle = eye.cells["vs_toggle_vname"]
        clk = toggle["CLK"]
        require(kind == "_RE" and toggle["Q"] == "vs_toggle" and toggle["CE"] == "vs"
                and toggle["R"] == "release_clock[2]", "toggle launch")
        eye.chain("release_clock", "1'b0", clk, "arst", "P")
        eye.gray(4, (clk, "release_clock[2]"), ("nt_clk", "arst"))
        seen.add(clk)
    require(seen == {"nt_pclk_a", "nt_pclk_b"}, "one clock per eye")
    for i, eye in enumerate(("a", "b"), 1):
        pair.chain(f"hs{i}", "nt_href_"+eye, "nt_clk", "rr[2]")
        pair.chain(f"s{i}_sync", f"cam{i}_vs_tog_async", "nt_clk", "rr[2]")
    stream = Check(modules["osh4_stream_v20"])
    stream.gray(5, ("nt_clk", "rst"), ("nt_tx", "trst"))
    stream.chain("cable", "nt_link", "nt_tx", "trst")
    return dict(profile=profile, net_sha256=checksum(vm), pointer_launch=26,
                pointer_sync=52, timestamps=12, link=3, reset_release=12,
                reset_replicas=copies, mtbf_hours=None, skew_ps=None, physical_io_pass=None)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--stage", default="rgb32")
    cli.add_argument("--save", action="store_true")
    args = cli.parse_args()
    require(re.fullmatch(r"[a-zA-Z0-9_]{1,32}", args.stage), "run name")
    target = OUT/args.stage
    require(target.resolve() == target, "indirect run")
    report = json.dumps(audit(target), sort_keys=True, indent=2)+"\n"
    path = target/"cdc.json"
    if args.save:
        write(path, report)
    if path.exists():
        require(report == path.read_text(), "netlist changed")
    print(report)
