"""Independent scoring process: verify the complete prediction before opening targets."""
from argparse import ArgumentParser
import json

from partial_predict import METHODS, checks, d, digest, folder, reference, save, source


def main(run, expected):
    root = folder(run)
    path = root / "predictions.json"
    d.require(expected == digest(path) == path.with_suffix(".sha256").read_text("ascii").strip(),
              "bad_prediction_seal")
    receipt = json.loads(path.read_bytes())
    baseline = reference.baseline()
    rows = receipt["rows"]
    d.require(receipt["origin"] == "E97_development_partial_v20" and receipt["approved_dev"] and
              receipt["baseline"] == reference.DIGEST and receipt["source"] == source() and
              receipt["blind"] is receipt["board"] is receipt["operator_confirmed"] is False and
              tuple(receipt["methods"]) == METHODS and set(rows) == set(baseline["rows"]) and
              receipt["checked_exposures"] == 27 * 8, "invalid_provenance")
    for key, row in rows.items():
        single = row["single"]
        d.require(single == baseline["rows"][key]["refine"] and
                  row["attempted"] == ("dims" not in single), "altered_reference")
        for name in METHODS:
            out = row[name]
            d.require(checks.shape(out, baseline["camera"]) == out, "invalid_geometry")
            if "dims" in single:
                d.require(out == single, "replaced_original")
            elif "dims" in out:
                refs = row["witnesses"]
                d.require(len(set(refs)) == len(refs) >= 2 and key not in refs and
                          all(rows[k]["eligible_faces"] > 0 for k in refs) and
                          row["audit"]["publishable"] is False, "unverified_correspondence")
    # Label access is here only, after all predictions and anchor links are immutable.
    from grade_repeat import targets
    truth = targets()
    d.require(len(truth) == 21 and set(truth) < set(rows), "incomplete_targets")
    details, summary = {}, {}
    for name in METHODS:
        stats = dict(targets=21, empty=6, false_alarms=0, models=0, pass_sides=0,
                     pass_four=0, recovered=0, dimension_conflicts=0)
        for key, row in rows.items():
            estimate = row[name]
            if key not in truth:
                stats["false_alarms"] += int("dims" in estimate)
                continue
            if "dims" not in estimate:
                continue
            stats["models"] += 1
            dims, cap = truth[key]
            relative = d.np.asarray(estimate["dims"]) / dims
            err = abs(d.np.r_[relative, relative.prod()] - 1.) * 100.
            stats["pass_sides"] += int(max(err[:3]) < cap)
            stats["pass_four"] += int(max(err) < cap)
            if row["attempted"]:
                refs = row["witnesses"]
                compatible = all(k in truth and truth[k][0] == dims for k in refs)
                stats["recovered"] += 1
                stats["dimension_conflicts"] += int(not compatible)
                details.setdefault(key, {})[name] = dict(errors_pct=err.tolist(), cap_pct=cap,
                    sides=bool(max(err[:3]) < cap), four=bool(max(err) < cap),
                    compatible_reference_dimensions=compatible)
                print(name, key[:6], "LWHV errors %", err.round(3), "limit", cap,
                      "same_dimension_class", compatible)
        summary[name] = stats
        print(name, stats)
    save(root / "score.json", dict(origin=receipt["origin"], prediction_sha256=expected,
         operator_confirmed=False, blind=False, board=False,
         summaries=summary, recovered=details))


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("prediction_sha256")
    args = parser.parse_args()
    main(args.run, args.prediction_sha256)
