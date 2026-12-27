"""Reproducible OSH4 transport arithmetic and generic synchronous RAM checks."""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess

from check_stream import HERE, OUT, ROOT, RTL, SOURCES, check, sha


PIXELS = 1280*720
SLOT = 512
WIRE_BYTES = 8+14+20+8+1348+4+12
MAC = 125_000_000
CLK = 54_000_000
PERIOD = 1728*750


def logical_memories():
    sources = [*SOURCES, RTL/"osh4_mux_v20.v", RTL/"osh4_history_v20.v",
               RTL.parent/"contest_v9/contest_crc_v9.v", HERE/"tb_osh4_mix.sv"]
    oss = Path(os.environ.get("PG200_OSS", "D:/cerc01/oss-cad-suite"))
    env = dict(os.environ, PATH=os.pathsep.join([str(oss/"lib"), str(oss/"bin"), os.environ["PATH"]]),
               TMP=str(OUT), TEMP=str(OUT))
    names = " ".join(f.relative_to(ROOT).as_posix() for f in sources)
    design = OUT/"shape.json"
    cmd = (f"read_verilog -sv -DOSH4_HISTORY {names}; hierarchy -check -top tb_osh4_mix; "
           "proc; opt; check -assert; memory_dff; memory_collect; opt_clean; check -assert; stat; "
           f"write_json {design.relative_to(ROOT).as_posix()}")
    subprocess.run([oss/"bin/yosys.exe", "-q", "-l", OUT/"shape.log", "-p", cmd],
                   check=True, cwd=ROOT, env=env, timeout=90)
    netlist = json.loads(design.read_text(encoding="utf-8"))
    memories = []
    for module in netlist["modules"].values():
        for name,cell in module["cells"].items():
            if cell["type"] != "$mem_v2":
                continue
            p = cell["parameters"]
            check(all(int(p[k],2) == 1 for k in ("RD_PORTS","WR_PORTS","RD_CLK_ENABLE",
                  "WR_CLK_ENABLE","RD_CLK_POLARITY","WR_CLK_POLARITY")), "not synchronous 1R1W")
            cd = cell["connections"]
            split = cd["RD_CLK"]!=cd["WR_CLK"]
            check(split == (name in ("payload","tags")), "wrong RAM clock domain")
            memories.append((name, int(p["SIZE"],2), int(p["WIDTH"],2)))
    expected = [("ages",8,32), ("fifo",32,256), ("headers",8,257),
                ("payload",1024,40), ("payload",4096,40), ("tags",64,32), ("tags",256,32)]
    check(sorted(memories)==expected, "changed buffer geometry")
    return dict(memories=expected,bits=sum(n*b for _,n,b in expected),
                sources={p.name:sha(p.read_bytes()) for p in sources})


def queue_slots(times, commit, spacing, extra_cycles):
    # Deterministic schedule model only. Allow 12 GMII clocks after release
    # and six for read-pointer visibility. Reserve the current partial slot.
    def high(t):
        return (t*MAC+CLK-1)//CLK
    begin = [high(t) for t in times[::SLOT]]
    ends = [high(t) for t in times[SLOT-1::SLOT]]
    ends[-1] = high(commit)
    end_tx = expired = peak = 0
    retire = []
    for b,e in zip(begin,ends):
        while expired < len(retire) and retire[expired] <= b:
            expired += 1
        peak = max(peak, 1+len(retire)-expired)
        end_tx = max(end_tx, e+12) + spacing + extra_cycles
        retire.append(end_tx+6)
    return dict(peak_including_partial=peak, finish_ticks=end_tx,
                by_24_ms=end_tx<=high(PERIOD), fits_16_slots=peak<=16)


def budget(core):
    cases = {"paced":([y*1728+x for y in range(720) for x in range(1280)],1294273),
             "continuous":(range(PIXELS),942168)}
    if core:
        path = ROOT/".sim_out/v20/core/hd54"
        records = (path/"simulation.log").read_text(encoding="ascii").splitlines()
        check("metric=off" in records[0] and records[-1].startswith("PASS "), "synthetic trace missing")
        times = []
        with (path/"runs.csv").open(encoding="ascii") as f:
            for row in csv.DictReader(f):
                if int(row["frame"])==1:
                    t,n = int(row["start"]),int(row["length"])
                    times.extend(range(t,t+n))
        check(len(times)==PIXELS and times[0]==23826 and times[-1]==1261713, "wrong core schedule")
        cases["synthetic_core"]=(times,1294273)
    occupancies = {key: {ticks: queue_slots(times,commit,1418,ticks) for ticks in (0,80,160,200)}
                   for key,(times,commit) in cases.items()}
    check(occupancies["paced"][0]["fits_16_slots"] and
          not occupancies["continuous"][0]["fits_16_slots"], "capacity experiment")
    rates = []
    for fps in (30,40,CLK/PERIOD,42,45,48,60):
        rates.append(dict(fps=fps,live_mbps=1800*8*WIRE_BYTES*fps/1e6,
                          mix_mbps=1992*8*WIRE_BYTES*fps/1e6,
                          full_mbps=5040*8*WIRE_BYTES*fps/1e6,
                          mix_pps=1992*fps,active_dvp_mhz=2*PIXELS*fps/1e6,
                          yuyv_3024x750_mhz=3024*750*fps/1e6,
                          rgb565_vendor_timing_mhz=2*1892*740*fps/1e6,
                          mix_engine_idle_pct=100*(1-1992*1418*fps/MAC)))
    return dict(occupancy=occupancies,rates=rates,history=dict(
        reserved=8*8388608,stored=8*8*PIXELS,pixels=8*PIXELS,
        encoded_bytes=8*7*PIXELS,record_mean_MB_s=8*PIXELS*CLK/PERIOD/1e6,
        record_peak_MB_s=CLK*8/1e6,replay_seconds=8*5040/192*PERIOD/CLK))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core",action="store_true",help="include synthetic depth valid timestamps")
    parser.add_argument("--ram",action="store_true",help="also verify synchronous 1R1W memories in Yosys")
    args = parser.parse_args()
    check(OUT.resolve()==OUT, "unexpected output alias")
    OUT.mkdir(parents=True,exist_ok=True)
    result = budget(args.core)
    if args.ram:
        result["ram"] = logical_memories()
    (OUT/"budget.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    main()
