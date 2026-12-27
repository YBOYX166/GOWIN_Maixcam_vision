"""Sealed experiment. Optical scene metadata are inaccessible to the fitter."""
from argparse import ArgumentParser
import json
from pathlib import Path

import pose_scene
from hd_predict import CORE, HERE, OUT, ROOT, cv2, digest, fingerprint, native, require, source, write
from geometry_v11.v20 import hd, partial
from udp_contest_v9 import reliable


def versions():
    paths = [*HERE.glob("pose_*.py"), *(CORE/"v20").glob("partial*.py")]
    return {**source(), **{p.relative_to(ROOT).as_posix(): digest(p) for p in paths}}


def path(run):
    require(run.isascii() and run.replace("_", "").isalnum(), "invalid_run")
    directory = OUT / run
    require(directory.resolve() == directory, "redirected_output")
    return directory


def predict(enroll, frames, cam, gallery):
    before = fingerprint(frames)
    model, audit = hd.reconstruct(frames, cam)
    result = dict(single=model, single_reason=audit["reason"], sensor_sha256=before)
    if enroll:
        require(model is not None, "failed_auxiliary_fit")
        anchor = partial.enroll(frames, cam, model)
        require(anchor.views, "no_visible_print")
        result["faces"] = len(anchor.views)
        gallery.append(anchor)
    else:
        require(len(gallery) == 2, "missing_complete_observations")
        box, trace = partial.reconstruct(frames, cam, gallery)
        require(trace["publishable"] is False and trace["identity_confirmed"] is False,
                "unverified_identity")
        result.update(candidate=box, trace=trace)
        if box:
            last = frames[-1]
            q = last["disp_q"]
            result["current"] = hd.check_q6(q, reliable(q, last["conf"]), cam, box)
    require(fingerprint(frames) == before, "changed_sensor")
    return result


def main(run):
    cv2.setNumThreads(1)
    require(native.connect(), "native_library_required")
    folder = path(run)
    folder.mkdir(parents=True, exist_ok=False)
    saved = versions()
    rows, gallery = [], []
    for i, (enroll, frames, cam) in enumerate(pose_scene.data()):
        row = predict(enroll, frames, cam, gallery)
        rows.append(row)
        print(i, row["single_reason"], row.get("trace", {}).get("reason", "enrolled"), flush=True)
        del frames
    require(saved == versions(), "mixed_sources")
    seal = write(folder / "predictions.json", dict(origin="analytic_partial_v20", source=saved,
                 board=False, blind=False, verified=False, rows=rows))
    print("sha256", seal)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("run")
    main(parser.parse_args().run)
