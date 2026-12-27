"""Check DVP line integrity, backpressure, overflow and skew rejection without hardware."""
import argparse
import json
import re
import run

if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", default="mode_model")
    cli.add_argument("--name", default="modes")
    cli.add_argument("--fmt", type=int, choices=range(3), nargs="+", default=[0, 1, 2])
    cli.add_argument("step", choices=("build", "run", "all"), nargs="?", default="all")
    args = cli.parse_args()
    for name in (args.model, args.name):
        run.require(re.fullmatch(r"[A-Za-z0-9_]{1,28}", name), "output")
    files = {name + ".v": (run.HD / "fpga_sys" / (name + ".v")).read_bytes()
             for name in ("hd_dvp_rows_v20", "hd_ingress_v20", "pair_timestamp_v6")}
    for fmt in args.fmt:
        parameters = dict(FMT=fmt, SWAP=int(fmt == 1))
        d = run.OUT / f"{args.model}_{fmt}"
        target = run.OUT / f"{args.name}_{fmt}"
        run.require(d.resolve() == d and target.resolve() == target, "indirect output")
        if args.step in ("build", "all"):
            run.build(d, files, "hd_ingress_v20", parameters)
        if args.step in ("run", "all"):
            run.require(json.loads((d / "sources.json").read_bytes())["parameters"] == parameters,
                        "wrong ingress configuration")
            run.run(d, target.name, files, "modes.cpp",
                    [f"-DFORMAT={fmt}", "-DSWAP=" + str(parameters["SWAP"])])
