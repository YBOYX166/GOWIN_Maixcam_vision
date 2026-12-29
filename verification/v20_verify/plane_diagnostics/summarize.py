"""Aggregate the sealed face tests. No image decoding or tape labels."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import median
import json
import math
import re


def stats(records):
    axis = [r["axial"] for r in records]
    slope = [r["slant"] for r in records]
    faces = [f for r in axis for f in r["faces"]]
    tilted = [f for r in slope for f in r["faces"]]
    for r in axis + slope:
        if not r["diagnostic_only"] or r["metric_authorized"] or r["accuracy_verified"]:
            raise ValueError("mixed_authority")

    def number(x):
        return type(x) in (float, int) and math.isfinite(x)

    compare = [f for f in faces if all(
        f[k] and number(f[k]["plane_abs_p90_px"]) and number(f[k]["model_abs_p90_px"])
        for k in ("supported", "unsupported"))]

    def pairs(field):
        a = [f["supported"][field] for f in compare]
        b = [f["unsupported"][field] for f in compare]
        return dict(supported=median(a) if a else None, missing=median(b) if b else None,
                    smaller=sum(x < y for x,y in zip(a, b, strict=True)))

    held = [f for f in tilted if "baseline_mae_px" in f]
    return dict(poses=len(records), shapes=sum(r["has_model"] for r in records),
        axial=dict(faces=len(faces), reasons=dict(Counter(f["reason"] for f in faces)),
                   paired=len(compare), plane=pairs("plane_abs_p90_px"),
                   original=pairs("model_abs_p90_px"), cells=pairs("tiles"),
                   repeated=sum(f["stripe"] is not None for f in faces)),
        slant=dict(faces=len(tilted), reasons=dict(Counter(f["reason"] for f in tilted)),
                   challenged=len(held), improved=sum(f["forward_mae_px"] < f["baseline_mae_px"]
                                                      for f in held),
                   confirmed=sum(f["status"] == "supported" for f in tilted),
                   medians={k:median(f[k] for f in held) if held else None for k in
                            ("baseline_mae_px", "forward_mae_px", "reverse_mae_px")}))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("seal")
    a = parser.parse_args()
    p = Path(__file__).resolve().parents[3]/".sim_out/v20/plane_diagnostics"/a.tag/"observations.json"
    if not re.fullmatch("[0-9]{2}", a.tag) or p.resolve() != p:
        raise ValueError("bad_tag")
    raw = p.read_bytes()
    if sha256(raw).hexdigest() != a.seal:
        raise ValueError("unsealed")
    d = json.loads(raw)
    if (d["blind"] or d["board"] or not d["development_only"] or d["exposures"] != 216
            or len(d["reports"]) != 27):
        raise ValueError("scope")
    print(json.dumps(stats(d["reports"]), sort_keys=True, allow_nan=False))
