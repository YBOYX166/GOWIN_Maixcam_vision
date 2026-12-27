"""Independent post-seal geometry scoring, with every failure in the denominator."""
from argparse import ArgumentParser
from collections import Counter
from itertools import product
import json

from hd_predict import OUT, digest, measure, np, require, scene, source, write

LIMIT = {500: 1., 1000: 1.5, 2000: 2., 3000: 3.}


def score(item, model):
    if item.form == "empty":
        return dict(false_positive=model is not None)
    if model is None:
        return dict(pass_sides=False, pass_all=False)
    dims = scene.DIMS[item.form]
    actual = [*dims, float(np.prod(dims) * .001), item.distance]
    estimate = [*model["dims"], model["volume_cm3"], model["rig_range_mm"]]
    err = abs(np.asarray(estimate) / actual - 1.) * 100.
    require(np.isfinite(err).all(), "nonfinite_prediction")
    return dict(errors_pct=err.tolist(), pass_sides=bool(max(err[:3]) < LIMIT[item.distance]),
                pass_all=bool(max(err) < LIMIT[item.distance]))


def quantile(values):
    return np.round(np.percentile(values, [50, 90, 95], axis=0), 4).tolist() if values else []


def summary(group):
    targets = [r for r in group if r["form"] != "empty"]
    outputs = [r for r in targets if "errors_pct" in r]
    probes = [r["probe"] for r in group if r["probe"]]
    return dict(count=len(targets), modeled=len(outputs),
                side_pass=sum(r["pass_sides"] for r in targets),
                all_pass=sum(r["pass_all"] for r in targets),
                clipped=sum(r["cropped"] for r in targets),
                d96_over=sum(r["d96_exceeded"] for r in targets),
                rejected=dict(Counter(r["reason"] for r in targets if "errors_pct" not in r)),
                false_positives=sum(r.get("false_positive", False) for r in group),
                empty=len(group) - len(targets),
                lwhvr_pct=quantile([r["errors_pct"] for r in outputs]),
                worst_side_pct=quantile([max(r["errors_pct"][:3]) for r in outputs]),
                static_ms=quantile([r["elapsed_ms"] for r in targets]),
                probe_ms=quantile([v for p in probes for v in p["times_ms"]]),
                probe_supported=sum(p["supported"] for p in probes), probes=8 * len(probes))


def compare(rows):
    out = {}
    for mode in scene.MODES:
        group = [r for r in rows if r["mode"] == mode]
        slices = {"all": group}
        for key in ("distance", "form", "material", "yaw"):
            for value in sorted({r[key] for r in group}):
                slices[f"{key}_{value}"] = [r for r in group if r[key] == value]
        out[mode] = {k: summary(g) for k, g in slices.items()}
    lookup = {(r["seed"], r["mode"]): r for r in rows}
    for mode in scene.MODES[1:]:
        shared = [r for r in rows if r["mode"] == "vga" and "errors_pct" in r
                  and "errors_pct" in lookup[r["seed"], mode]]
        out[mode]["paired_vga"] = summary(shared)
        out[mode]["paired_hd"] = summary([lookup[r["seed"], mode] for r in shared])
    return out


def main(run, expected, rerender=False):
    require(run.isascii() and run.replace("_", "").isalnum(), "run_name")
    folder = OUT / run
    path = folder / "predictions.json"
    require(digest(path) == expected, "prediction_seal")
    result = json.loads(path.read_text(encoding="utf-8"))
    require(result["type"] == "analytic_hd" and result["simulated_q6"]
            and not result["board"] and not result["blind"], "wrong_origin")
    require(result["source"] == source(), "source_changed")
    samples = result["rows"]
    require(len(samples) == len({r["pixel_sha256"] for r in samples}), "duplicate_input")
    rows = []
    for (item, mode), prediction in zip(product(scene.matrix(), scene.MODES), samples, strict=True):
        cam = scene.camera(mode)
        require(prediction["camera"] == cam, "mixed_sensor")
        if rerender:
            from hd_predict import fingerprint
            require(fingerprint(scene.frames(item, cam)) == prediction["pixel_sha256"],
                    "wrong_synthetic_pixels")
        box = prediction["box"]
        if box is not None:
            recovered = measure.geometry(box["dims"], box["corners"], cam, box["xyz"],
                                         (cam["width"], cam["height"]))
            require(box["accuracy_verified"] is False and
                    all(np.allclose(box[k], v) for k, v in recovered.items()), "geometry_mismatch")
        audit = prediction["audit"]
        rows.append(dict(**scene.truth(item, mode), **score(item, box), reason=audit["combined"],
                         elapsed_ms=audit["elapsed_ms"], probe=prediction.get("same_burst_probe")))
    table = compare(rows)
    signature = write(folder / "score.json", dict(summary=table, rows=rows, board=False,
                      blind=False, prediction_sha256=expected, synthetic_rechecked=rerender))
    for mode in scene.MODES:
        print(mode, table[mode]["all"])
        for distance in LIMIT:
            summary_ = table[mode]["distance_" + str(distance)]
            print(distance, *(summary_[k] for k in ("count", "modeled", "side_pass", "all_pass",
                                                     "worst_side_pct")))
    print(folder.name, "score_sha256", signature)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("prediction_sha256")
    parser.add_argument("--rerender", action="store_true", help="also recompute every raw packet SHA")
    args = parser.parse_args()
    main(args.run, args.prediction_sha256, args.rerender)
