"""Read the physics specification after checking the immutable HD prediction file."""
from argparse import ArgumentParser
import json
from pose_predict import digest, path, pose_scene, require, versions, write
from pose_scene import sim, np


def score(model, truth):
    if model is None:
        return None
    ratio = np.asarray(model["dims"]) / truth["dims"]
    return (100. * abs(np.r_[ratio, ratio.prod(), model["rig_range_mm"]/truth["distance"]] - 1.)).tolist()


def main(run, seal):
    f = path(run) / "predictions.json"
    require(digest(f) == seal, "prediction_seal")
    stored = json.loads(f.read_bytes())
    require(stored["origin"] == "analytic_partial_v20" and stored["source"] == versions()
            and not stored["verified"] and not stored["blind"] and not stored["board"],
            "unverified_protocol")
    results = []
    for record, (role, scene, _, lost) in zip(stored["rows"], pose_scene.protocol(), strict=True):
        if role == "enroll":
            continue
        tested = record["candidate"]
        trace = record["trace"]
        require(not trace["publishable"] and not trace["identity_confirmed"], "identity_claim")
        if role != "query":
            print(role, trace["reason"])
            results.append(dict(role=role, false_association=tested is not None, reason=trace["reason"]))
            continue
        truth = sim.truth(scene, "hd_crop")
        control, experiment = (score(r, truth) for r in (record["single"], tested))
        current = record.get("current", {}).get("ok", False)
        print(scene.distance, lost, np.round(control, 3) if control else None,
              np.round(experiment, 3) if experiment else None, current)
        results.append(dict(role=role, lost_side_q6=lost, distance=scene.distance, yaw=scene.yaw,
                            single_pct=control, associated_pct=experiment, endpoint=current))
    print("score", write(path(run) / "score.json", dict(predictions=seal, results=results)))


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("seal")
    main(**vars(parser.parse_args()))
