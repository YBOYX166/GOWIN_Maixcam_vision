"""Run a digital two-eye pin fixture at the real 27 MHz counter settings."""
import argparse
import json
import re

import sensor
import sensor_y8
import run

TOP = "tb_hd_sensor_pins_v20"


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("step", choices=("build", "run", "all"), default="all", nargs="?")
    cli.add_argument("--model", default="pins_model")
    cli.add_argument("--name", default="pins")
    cli.add_argument("--modes", type=int, choices=range(4), nargs="+", default=[0, 2])
    args = cli.parse_args()
    for nm in (args.model, args.name):
        run.require(re.fullmatch(r"[a-zA-Z0-9_]{1,28}", nm), "run name")
    for mode in args.modes:
        files = (sensor_y8 if mode == 3 else sensor).sensor_sources()
        files[TOP+".v"] = (run.HERE/(TOP+".v")).read_bytes()
        model = run.OUT/f"{args.model}_{mode}"
        dest = run.OUT/f"{args.name}_{mode}"
        run.require(model.resolve() == model and dest.resolve() == dest, "indirect output")
        if args.step in ("all", "build"):
            run.build(model, files, TOP, {"MODE": mode})
        if args.step in ("all", "run"):
            run.require(json.loads((model/"sources.json").read_bytes())["parameters"] == {"MODE": mode},
                        "different sensor profile")
            run.run(model, dest.name, files, "pins.cpp", [f"-DMODE={mode}"])


if __name__ == "__main__":
    main()
