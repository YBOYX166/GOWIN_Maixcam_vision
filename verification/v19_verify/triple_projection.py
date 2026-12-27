"""Check the three-pose median against sealed numerical corners; no frames."""
from argparse import ArgumentParser
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import sys

import dev_roll as d
import duel_repeat as rep
from geometry_v11.quality import repeat_projection as audit


def version():
    modules = [__file__, audit.__file__, audit.measure.__file__, audit.lines.__file__,
               audit.lines.panels.__file__]
    return {**rep.code(), **{Path(f).name:sha256(Path(f).read_bytes()).hexdigest() for f in modules}}


def prior(name):
    combos = d.read(name)
    d.require(combos["type"] == "triple_diagnostic" and combos["source"] == rep.code()
              and combos["development_only"] and combos["operator_confirmed"] is
              combos["blind"] is combos["accuracy_verified"] is combos["live"] is False,
              "untrusted combinations")
    receipt = combos["inputs"]["action"]
    models = d.read(receipt["name"])
    d.require(sha256(d.path(receipt["name"]).read_bytes()).hexdigest() == receipt["digest"]
              and models["type"] == "duel_e97_v1" and models["route"] == "action"
              and models["development_only"] and models["blind"] is models["board"]
              is models["accuracy_verified"] is False and len(models["rows"]) == 27
              and [tuple(r["ids"]) for r in combos["rows"]] ==
              list(combinations(sorted(models["rows"]), 3)), "wrong population")
    return combos, models


def predict(name):
    source = version()
    combos, models = prior(name)
    outputs = []
    for item in combos["rows"]:
        med = item["action"].get("rows", {}).get("median")
        if med is None:
            outputs.append(None)
            continue
        boxes = [models["rows"][key]["solo"] for key in item["ids"]]
        d.require(d.np.allclose(med, d.np.median([b["dims"] for b in boxes], axis=0)), "wrong spans")
        outputs.append(audit.check([b["corners"] for b in boxes], med, models["camera"]))
    d.require(source == version() and "grade_repeat" not in sys.modules and
              "joint_score" not in sys.modules, "prediction scope")
    d.save("reproj_pred", dict(type="triple_reprojection", source=source, name=name,
           prior=sha256(d.path(name).read_bytes()).hexdigest(), checks=outputs,
           blind=False, accuracy_verified=False, development_only=True, operator_confirmed=False))


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("name")
    predict(**vars(parser.parse_args()))
