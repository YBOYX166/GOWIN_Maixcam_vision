"""Compare on-wire optical geometry with a sealed file prediction. No labels."""

import json
from argparse import ArgumentParser
from pathlib import Path
from hashlib import sha256
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / ".sim_out/v20"


def require(condition, why):
    if not condition:
        raise ValueError(why)


def verified(p, sig):
    require(p.is_file() and p == p.resolve() and p.is_relative_to(OUT), "indirect_path")
    data = p.read_bytes()
    require(sha256(data).hexdigest() == sig, "wrong_receipt")
    return json.loads(data)


def geometry(a, b):
    for k in ("dims", "volume_cm3", "xyz", "corners", "rig_range_mm", "left", "right"):
        left = np.asarray(a[k], float)
        right = np.asarray(b[k], float)
        require(
            left.shape == right.shape and np.isfinite(left).all() and np.array_equal(left, right),
            "changed_" + k,
        )


def compare(report, trace, record):
    require(
        report["unchanged"]
        and not report["physical"]
        and not report["blind"]
        and report["synthetic"]
        and not report["metric_authorized"],
        "invalid_origin",
    )
    arg = report["args"]
    i = arg["block"]
    require(
        not record["physical"]
        and not record["blind"]
        and record["synthetic"]
        and arg["seal"] == record["source"]
        and arg["suite"] == record["suite"]
        and i in (0, 1, 2)
        and report["inputs"] == record["slots"][4 * i : 4 * i + 4],
        "different_inputs",
    )
    expected = record["poses"][i]
    estimated = report["report"]
    require(
        estimated is not None
        and not estimated["metric_authorized"]
        and not estimated["current"]
        and estimated["accepted"] == expected["accepted"]
        and estimated["reason"] == expected["reason"]
        and estimated["legacy_ok"] == expected["legacy_ok"]
        and estimated["continuity"] == expected["continuity"],
        "changed_verdict",
    )
    require(
        len(estimated["seeds"]) == len(expected["seeds"]) == len(report["express"]) == 3,
        "missing_angle",
    )
    for a, r, b in zip(estimated["seeds"], report["express"], expected["seeds"], strict=True):
        ev = a["evidence"]
        require(
            ev["source"] == record["source"]
            and ev["detector"] == ("extent" if arg["mode"] == "extent" else "upright")
            and ev["grid_sha"] == report["grid"]
            and ev["source_crc_verified"]
            and not ev["holdout_raw_present"]
            and len(ev["native_crc"]) == 8
            and len(ev["live_crc"]) == 11
            and r["crc"] == ev["native_crc"]
            and a["reason"] == b["reason"],
            "unverified_transport",
        )
        if b["model"] is not None:
            geometry(a["model"], b["model"])
    for a, b in zip(estimated.get("views", []), expected.get("views", []), strict=True):
        geometry(a, b)
    tx = trace["spans"]
    live = trace["textures"]
    js = trace["browser"]
    seq = list(range(1, len(tx) + 1))
    require(
        len(tx) == len(live) == len(js) == report["draws"]
        and [x["seq"] for x in live] == seq
        and [x["seq"] for x in js] == seq
        and all(x["status"] == "draw" for x in js),
        "not_all_drawn",
    )
    require(
        all(
            l["tick"] == d["tick"]
            and l["complete"] == d["complete"]
            and 0 <= d["ack"] - d["complete"] < 0.120
            and (
                not l["selected"]
                or (estimated["eligible"] and l["original"] and l["valid"] and l["combined"])
            )
            for l, d in zip(live, js, strict=True)
        ),
        "unrelated_picture",
    )
    removed = 0
    for period in report["bands"]:
        first = period["empty_seq"] - 1
        after = live[first : first + 11]
        require(
            len(after) == 11 and not any(x["valid"] or x["selected"] or x["geometry"] for x in after),
            "old_model",
        )
        removed += len(after)
    return dict(
        frames=len(js),
        identical_proposals=len(expected["seeds"]),
        identical_poses=len(expected.get("views", [])),
        empty_frames=removed,
        eligible=estimated["eligible"],
        minute_transport=report["minute_transport"],
        current=False,
        metric_authorized=False,
    )


def main():
    p = ArgumentParser()
    for name in ("run", "run_sha", "prediction", "prediction_sha"):
        p.add_argument(name)
    a = p.parse_args()
    d = OUT / "multi_chain" / a.run
    r = verified(d / "summary.json", a.run_sha)
    t = verified(d / "trace.json", r["signature"])
    ref = verified(OUT / "optical_warp" / a.prediction / "triad.json", a.prediction_sha)
    print(json.dumps(compare(r, t, ref), sort_keys=True))


if __name__ == "__main__":
    main()
