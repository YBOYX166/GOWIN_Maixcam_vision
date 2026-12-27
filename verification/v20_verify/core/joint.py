"""Replay dual DVP into the exact digital source snapshot selected for PDS."""
import argparse
import re

from chain import DUT, OUT, require, verify_stage
from run import build, run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", default="chain")
    parser.add_argument("--model", default="joint_model")
    parser.add_argument("--name", default="joint")
    parser.add_argument("--cal30", action="store_true", help="RGB565 86.4 MHz / 3784 / 750")
    parser.add_argument("--tail", action="store_true", help="RGB565 94.56 MHz, truncate final row")
    parser.add_argument("--probe", action="store_true", help="two-frame tail fault reproducer")
    parser.add_argument("--planes", action="store_true", help="four slanted planes with fractional disparities")
    parser.add_argument("step", choices=("build", "run", "all"), nargs="?", default="all")
    args = parser.parse_args()
    for part in (args.stage, args.model, args.name):
        require(re.fullmatch(r"[A-Za-z0-9_]{1,32}", part), "run name")
        require((OUT / part).resolve() == OUT / part, "indirect output")
    selected = OUT / args.stage
    profile = verify_stage(selected)
    rgb = profile in ("rgb32", "fast32")
    require(not args.cal30 or rgb, "cal30 requires RGB565 fixture")
    require(not args.tail or (rgb and not args.cal30), "tail profile")
    require(not args.probe or args.tail, "probe requires tail stimulus")
    require(not args.planes or (profile in ("fast32", "y8") and not (args.cal30 or args.tail)),
            "fractional disparity profile")
    warp = profile != "reference"
    files = {p.name: p.read_bytes() for p in (selected / "src").glob("*.v")}
    require(len(files) == 31+warp, "source roster")
    model = OUT / args.model
    if args.step in ("build", "all"):
        build(model, files, DUT)
    if args.step in ("run", "all"):
        flags = ["-DWARP32"] if warp else []
        if rgb:
            flags.append("-DRGB565")
        if profile == "y8":
            flags.append("-DY8")
        if args.cal30:
            flags.append("-DCAL30")
        if args.tail:
            flags.append("-DTAIL")
        if args.probe:
            flags.append("-DPROBE")
        if args.planes:
            flags.append("-DPLANE_TEST")
        run(model, args.name, files, "joint.cpp", flags)


if __name__ == "__main__":
    main()
