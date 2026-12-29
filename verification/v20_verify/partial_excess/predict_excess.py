"""Two passes over the fixed E97 development roll. No labels or image export."""
from collections import Counter
import sys

from experiment import (METHODS, SCOPE, checks, controls, d, experiment, folder, native, np,
                        partial, require, room, save, source, stream, ungraded, verify)
from geometry_v11 import measure


def _roll(prior, plan, maps, camera):
    seen = set()
    for key, frames, cam in stream.samples():
        room()
        require(ungraded() and key in prior and key not in seen and cam == camera
                and not maps.flags.writeable and np.array_equal(plan.plan, maps.ravel())
                and all(plan.check(f.tobytes()) == 0 for f in frames), "unverified_inputs")
        seen.add(key)
        yield key, frames
        del frames
    require(seen == set(prior), "missing_development_inputs")


def _enroll(prior, plan, maps, camera):
    gallery, keys = [], []
    for key, frames in _roll(prior, plan, maps, camera):
        row = prior[key]
        if not row["attempted"]:
            try:
                anchor = partial.enroll(frames, camera, row["refine"])
            except measure.NUMERIC:
                anchor = None
            count = len(anchor.views) if anchor is not None else 0
            require(count == row["eligible"], "changed_eligible_faces")
            if count:
                gallery.append(anchor)
                keys.append(key)
        del frames
    return gallery, keys


def _query(frames, camera, gallery, keys, previous):
    old, trace, trials = experiment.reconstruct(frames, camera, gallery)
    slots = trace.get("support", [])
    support = [keys[i] for i in slots]
    reference = previous["front_bundle"]
    require(support == previous["witnesses"] and trace["reason"] == previous["audit"]["reason"]
            and (old is not None) == ("dims" in reference), "changed_control")
    negative = []
    if old is not None:
        require(np.allclose(old["corners"], reference["corners"], rtol=0., atol=.001)
                and trace["held_rim"]["edge"] == previous["audit"]["held_rim"]["edge"]
                and trace["directions"] == previous["audit"]["directions"], "changed_geometry")
        retired = trace.get("retired", {}).get("slot")
        require((keys[retired] if retired is not None else None) ==
                previous["audit"].get("retired", {}).get("source"), "changed_retirement")
        example = gallery[slots[0]]
        unrelated = [a for i, a in enumerate(gallery) if i not in slots and i != retired]
        for group in ([example, example], unrelated):
            model, audit, alternate = experiment.reconstruct(frames, camera, group)
            require(model is None and all(box is None for box, _ in alternate.values()),
                    "false_association")
            negative.append(audit["reason"])
    recorded = {}
    for method, (model, audit) in trials.items():
        require(model is None or model["publishable"] is False, "unexpected_release")
        shape = checks.shape(model if model else dict(reason=audit["reason"]), camera)
        recorded[method] = dict(model=shape, audit=checks.clean(audit))
    return dict(witnesses=support, control_reason=trace["reason"],
                negative_controls=negative, trials=recorded)


def main(code):
    require(np.__version__ == "2.0.2" and d.cv2.__version__ == "4.10.0"
            and ungraded() and native.connect(), "prediction_environment")
    room()
    root = folder(code)
    require(not root.exists(), "new_run_required")
    frozen = source()
    camera, digest, prior = controls()
    plan, maps, active = checks.setup()
    require(active == camera and plan.digest == digest, "calibration_mismatch")
    gallery, keys = _enroll(prior, plan, maps, camera)
    print("eligible views", len(keys), "peak MiB", room(), flush=True)
    queries = {}
    for key, frames in _roll(prior, plan, maps, camera):
        if prior[key]["attempted"]:
            queries[key] = _query(frames, camera, gallery, keys, prior[key])
        del frames
    del gallery
    require(controls() == (camera, digest, prior) and ungraded(), "changed_control_receipt")
    data = dict(scope=SCOPE, source=frozen, queries=queries, peak_mib=room())
    verify(data, camera, prior)
    for method in METHODS:
        print(method, Counter(q["trials"][method]["audit"]["reason"] for q in queries.values()))
    require(ungraded() and source() == frozen, "mixed_sources_or_labels")
    root.mkdir(parents=True, exist_ok=False)
    save(root / "predictions.json", data)


if __name__ == "__main__":
    main(sys.argv[1])
