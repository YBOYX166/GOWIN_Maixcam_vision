"""Re-check the archived native support. No access to gauge values or class labels."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import re

import dev_roll as d
import precision_benchmark as control
import refcheck_floor as floor

SOURCE = "precision_predictions_20261226_200540_547802.json"


def identity():
    root = d.ROOT/"verification"
    files = [Path(__file__), Path(floor.__file__), Path(d.__file__), Path(control.__file__)]
    files.extend(root/"v11_verify"/(stem+".py") for stem in (
        "studio_archive", "studio_batch", "dev_pixels", "hallway_replay", "live_binding"))
    return {p.relative_to(d.ROOT).as_posix():sha256(p.read_bytes()).hexdigest() for p in files}


def main(roster):
    d.require(re.fullmatch(r"refcheck_selection_\d{8}_\d{6}_\d{6}\.json", roster), "unknown selection")
    approved = d.read(roster)
    selection = approved["selection"]
    d.require(approved["type"] == "refcheck_selection" and len(selection) == 16 and
              set(selection.values()) == {"empty", "measured"} and not approved["images"]
              and not approved["labels"], "non-development receipt")
    d.require(sha256(d.path(SOURCE).read_bytes()).hexdigest() == approved["prediction"],
              "wrong sealed predictions")
    old = d.read(SOURCE)
    sources = identity()
    data, signals, bank = {}, {}, {}
    fixed = None
    # control.samples only enforces single-process reads on dev_roll.samples.
    # Unselected bursts are discarded before any optical or depth analysis.
    for token, frames, cam in control.samples():
        if token not in selection:
            continue
        d.require(token in old["rows"] and token not in data and token == d.digest(frames), "bad burst")
        if fixed is None:
            fixed = cam
        d.require(fixed == cam, "multiple camera models")
        item = old["rows"][token]
        body = item["refine"]
        measured = selection[token] == "measured"
        d.require(("dims" in body) == measured, "unsupported source")
        outcome, images, outside = floor.observe(frames, cam, body, item["trace"]["floor"])
        data[token] = outcome
        if measured:
            signals[token] = (images, outside)
        else:
            bank[token] = images
        d.require(d.digest(frames) == token, "frame changed")
    d.require(len(bank) == 6 and len(signals) == 10 and set(data) == set(selection), "missing records")
    for token, args in signals.items():
        data[token]["alignment"] = floor.background_motion(*args, bank)
    d.require(identity() == sources, "observation sources changed")
    print("measured and empty", len(signals), len(bank))
    print("background matches", sum(data[k]["alignment"]["valid"] for k in signals))
    print("original/re-fit normal difference degrees", d.summary([v["original_angle_deg"] for v in data.values()]))
    d.save("refcheck_measure", dict(type="refcheck_measure", selection=roster,
           roster_sha=sha256(d.path(roster).read_bytes()).hexdigest(), prediction=approved["prediction"],
           source=sources, camera=fixed, rows=data, development_only=True, hardware=False, blind=False,
           images=False, labels=False, deployable=False))


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("roster")
    main(**vars(cli.parse_args()))
