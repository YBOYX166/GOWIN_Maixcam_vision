"""Independent E97 landmark scoring. No target access before seal validation."""
import argparse
import json

from landmark_predict import d, checks, digest, folder, receipt, reference, save, source


def main(run, seal):
    path = folder(run) / "predictions.json"
    d.require(path.with_suffix(".sha256").read_text("ascii").strip() == digest(path) == seal,
              "bad_digest")
    data = json.loads(path.read_bytes())
    prior = receipt(data["previous"], data["previous_sha256"])
    baseline = reference.baseline()
    rows = data["predictions"]
    d.require(data["origin"] == "E97_development_landmarks" and source() == data["source"]
              and data["checked_exposures"] == 216 and not data["operator_confirmed"] and
              not data["blind"] and not data["board"] and
              set(rows) == set(prior["rows"]) == set(baseline["rows"]), "provenance")
    for key, row in rows.items():
        model = row["result"]
        original = baseline["rows"][key]["refine"]
        d.require(checks.shape(model, baseline["camera"]) == model, "invalid_output")
        if "dims" in original:
            d.require(original == model, "replaced_prediction")
        else:
            witnesses = row["witnesses"]
            d.require(row["trace"]["publishable"] is False and
                      witnesses == prior["rows"][key]["witnesses"] and
                      ("dims" not in model or (len(set(witnesses)) >= 2 and key not in witnesses and
                      row["trace"]["landmarks"]["tracks"] > 0)), "invalid_witnesses")
    from grade_repeat import targets
    truth = targets()
    d.require(len(truth) == 21 and set(truth) < set(rows), "missing_targets")
    report = {}
    stats = dict(targets=21, empty=6, models=0, pass_sides=0, pass_four=0, false_alarms=0)
    for key, row in rows.items():
        item = row["result"]
        if key not in truth:
            stats["false_alarms"] += int("dims" in item)
            continue
        if "dims" not in item:
            continue
        stats["models"] += 1
        dims, cap = truth[key]
        ratio = d.np.asarray(item["dims"]) / dims
        errors = 100. * abs(d.np.r_[ratio, ratio.prod()] - 1.)
        stats["pass_sides"] += int(max(errors[:3]) < cap)
        stats["pass_four"] += int(max(errors) < cap)
        if "trace" in row:
            report[key] = dict(errors_pct=errors.tolist(), cap_pct=cap)
            print(key[:6], errors.round(3), "cap", cap)
    print(stats)
    save(folder(run) / "score.json", dict(prediction_sha256=seal, summaries=stats, details=report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("seal")
    main(**vars(parser.parse_args()))
