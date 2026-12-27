"""Exercise the exact warp32 loader in Icarus including valid-CRC outliers."""
import argparse
import os
import re

from chain import OUT, SUITE, verify_stage
from run import ENV, HERE, command, require, write

if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--stage", default="warp32")
    cli.add_argument("--name", default="guard")
    args = cli.parse_args()
    stage, run = OUT/args.stage, OUT/args.name
    for d in (stage, run):
        require(re.fullmatch(r"[a-zA-Z0-9_]{1,32}", d.name) and d.parent == OUT and d.resolve() == d,
                "folder")
    require(verify_stage(stage) in ("warp32", "rgb32"), "warp32 or rgb32 required")
    run.mkdir()
    tb = "tb_hd_grid_guard_v20"
    write(run/(tb+".sv"), (HERE/(tb+".sv")).read_bytes())
    tools = SUITE/"bin"
    env = dict(ENV, PATH=os.pathsep.join([str(SUITE/"lib"), str(tools), ENV["PATH"]]))
    command([tools/"iverilog.exe", "-g2012", "-o", "tb.vvp", "-s", tb, tb+".sv",
             stage/"src/hd_grid_guard_v20.v", stage/"src/grid_commit_v9.v"],
            run, run/"compile.log", env=env)
    command([tools/"vvp.exe", "tb.vvp"], run, run/"simulation.log", env=env)
    report = (run/"simulation.log").read_text()
    print(report)
    require("PASS bounds" in report and report.count("case=") == 5, "loader checks")
