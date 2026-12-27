"""Second predeclared geometric route. Partial01 is replayed as a sealed control."""
import argparse
import json
import sys

import partial_predict as base
from partial_predict import checks, d, digest, folder, measure, native, partial, reference, save
import landmark


def source():
    return dict(base.source(), **{p.relative_to(base.ROOT).as_posix(): digest(p)
                                  for p in base.HERE.glob("landmark*.py")})


def receipt(run, expected):
    path = folder(run) / "predictions.json"
    d.require(path.with_suffix(".sha256").read_text("ascii").strip() == digest(path) == expected,
              "prior_digest")
    data = json.loads(path.read_bytes())
    d.require(data["origin"] == "E97_development_partial_v20" and
              data["source"] == base.source() and data["baseline"] == reference.DIGEST
              and not data["board"] and not data["blind"], "untrusted_control")
    return data


def main(run, previous, seal):
    d.require(base.ungraded() and "landmark_score" not in sys.modules and native.connect(),
              "ungraded_process_required")
    folder(run).mkdir(parents=True, exist_ok=False)
    frozen = source()
    baseline, prior = reference.baseline(), receipt(previous, seal)
    plan, maps, cam = checks.setup()
    d.require(cam == baseline["camera"] and plan.digest == baseline["grid_digest"], "camera_binding")
    rows, gallery, index, queries = {}, [], [], []
    for key, frames, camera in d.samples():
        d.require(key in baseline["rows"] and key not in rows and cam == camera and
                  not maps.flags.writeable and d.np.array_equal(plan.plan, maps.ravel()) and
                  all(plan.check(f.tobytes()) == 0 for f in frames), "unverified_pixels")
        shape = baseline["rows"][key]["refine"]
        if "dims" in shape:
            rows[key] = dict(result=shape)
            try:
                stored = partial.enroll(frames, cam, shape)
                if stored.views:
                    gallery.append(stored)
                    index.append(key)
            except measure.NUMERIC:
                pass
        else:
            rows[key] = {}
            queries.append((key, frames))
    d.require(len(queries) == 8 and len(gallery) == prior["active_gallery_size"]
              and set(rows) == set(prior["rows"]) == set(baseline["rows"]), "roster")
    for key, frames in queries:
        new, trace, old, audit = landmark.reconstruct(frames, cam, gallery)
        oldrow = prior["rows"][key]
        control = oldrow["front_bundle"]
        witness = [index[i] for i in audit.get("support", ())]
        d.require(witness == oldrow["witnesses"] and trace["publishable"] is False and
                  audit["publishable"] is False and d.digest(frames) == key, "changed_control")
        if old:
            d.require(d.np.allclose(old["corners"], control["corners"], atol=.001), "control_fit")
        else:
            d.require(new is None and audit["reason"] == control["reason"], "control_coverage")
        result = checks.shape(new if new else dict(reason=trace["reason"]), cam)
        rows[key] = dict(result=result, trace=checks.clean(trace), witnesses=witness)
        print(trace["reason"], trace.get("landmarks", {}).get("tracks", 0), flush=True)
    d.require(source() == frozen and base.ungraded() and "landmark_score" not in sys.modules,
              "mixed_inputs")
    save(folder(run) / "predictions.json", dict(origin="E97_development_landmarks", source=frozen,
         previous=previous, previous_sha256=seal, predictions=rows,
         checked_exposures=216, operator_confirmed=False, blind=False, board=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("previous")
    parser.add_argument("seal")
    main(**vars(parser.parse_args()))
