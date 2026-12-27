"""Predict at native optical addresses. This executable cannot read scores."""

from argparse import ArgumentParser
from pathlib import Path
import json
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "optical_core"))
import turn_resolve as policy
import optical_turn as optical
from turn_predict import rot, compare, require, measure, digest, hd
from geometry_v11.v20 import association, roof, surface_policy


def sources():
    return rot.sources(
        Path(__file__),
        Path(roof.__file__),
        Path(surface_policy.__file__),
        Path(association.__file__),
        Path(policy.__file__),
        Path(optical.__file__),
    )


def capture(name, file, sha):
    folder = compare.folder_name(name)
    path = folder / file
    require(digest(path) == sha, "changed_capture")
    result = json.loads(path.read_bytes())
    require(not result["blind"] and not result["physical"], "scope")
    return result


def rtl(origin, second, base, seal):
    prior = capture(base, "predictions.json", seal)
    require(
        prior["kind"] == "verilated" and len(prior["rows"]) == 13 and prior["code"] == compare.code(),
        "incomplete_base",
    )
    for i, row in enumerate(prior["rows"]):
        batch = (
            origin
            if (compare.folder_name(origin) / f"view{i:02d}" / "receipt.json").is_file()
            else second
        )
        frames, receipt, key = compare.read(batch, i)
        require(key == row["receipt"] and row["cam"] == receipt["cam"], "different_raw")
        yield frames, row["cam"], dict(
            row["complete"],
            pixel_sha256=row["pixel_sha256"],
            reason=surface_policy.classify(row["primary"], row["complete"]),
            top=row["primary"]["top"],
            source=row["primary"]["source"],
            facets=row["primary"]["facets"],
        )


def analytic(base, seal, batch):
    prior = policy.run.read(base, seal)
    require(prior["batch"] == batch, "changed_matrix")
    for (frames, cam), r in zip(rot.series(batch), prior["rows"], strict=True):
        require(cam == r["cam"], "changed_camera")
        yield frames, cam, r


def path(groups, key, cam):
    try:
        return association.resolve([r[key] for r in groups], cam, confirmed=True, fixed=False)
    except measure.NUMERIC as exc:
        return dict(compatible=False, reason=str(exc)[:88])


def predict(a):
    rot.cv2.setNumThreads(1)
    folder = compare.folder_name(a.label)
    folder.mkdir()
    frozen = sources()
    if a.mode == "rtl":
        require(a.native, "two_input_batches_required")
        series = rtl(*a.native, a.base, a.seal)
        previous = capture(a.reference, "model.json", a.selection)
        require(
            previous["sources"] == optical.sources() and previous["base"] == a.seal, "different_main"
        )
        views = previous["sets"]["rtl"]
        models = [r for g in views["groups"] for r in g["models"]] + [views["empty"]]
    else:
        series = analytic(a.base, a.seal, a.mode)
        previous = capture(a.reference, "selection.json", a.selection)
        require(
            previous["sources"] == policy.sources()
            and previous["base"] == a.seal
            and previous["batch"] == a.mode,
            "different_reference",
        )
        models = [r for g in previous["groups"] for r in g["models"]]
    records = []
    groups = []
    group = []
    with (folder / "events.jsonl").open("x", encoding="ascii") as out:
        for i, ((frames, cam, old), m) in enumerate(zip(series, models, strict=True)):
            require(
                old["pixel_sha256"] == rot.fingerprint(frames) and old["model"] == m["primary"],
                "different_observation",
            )
            roof_box, proof = roof.reconstruct(frames, cam)
            require(old["pixel_sha256"] == rot.fingerprint(frames), "input_modified")
            ok = surface_policy.eligible(old, roof_box)
            votes = {}
            if m["primary"] is not None:
                votes["primary"] = m["primary"]
            if (
                old["source"] == "measured_floor"
                and old["reason"] in ("ok", "missing_views")
                and old["facets"] != "single_plane_explains_corner"
                and m["independent"] is not None
            ):
                votes["independent"] = m["independent"]
            guarded = m["guarded"]
            best = roof_box if ok else guarded
            branches = {
                "base": guarded,
                "surface": roof_box,
                "preferred": best,
                "rescue": guarded or (roof_box if ok else None),
            }
            candidates = {k: {k: v} if v else {} for k, v in branches.items()}
            candidates["pair"] = dict(votes)
            if ok:
                votes["surface"] = roof_box
            candidates["joint"] = votes
            item = dict(
                hash=old["pixel_sha256"],
                branches=branches,
                trace=hd._plain(proof),
                primary_reason=old["reason"],
                admit=ok,
            )
            records.append(item)
            group.append(candidates)
            print(json.dumps(item, sort_keys=True, allow_nan=False), file=out, flush=True)
            if len(group) == 3:
                groups.append({k: path(group, k, cam) for k in group[0]})
                print(
                    "group",
                    len(groups),
                    [x["trace"]["reason"] for x in records[-3:]],
                    groups[-1]["joint"]["compatible"],
                )
                group = []
            del frames
    require(
        (len(records), len(groups)) == ((13, 4) if a.mode == "rtl" else (66, 22))
        and frozen == sources(),
        "coverage_or_code",
    )
    print(
        "PREDICT",
        a.label,
        rot.write(
            folder / "geometry.json",
            dict(
                pixels=records,
                tracks=groups,
                mode=a.mode,
                source=frozen,
                base=a.seal,
                selection=a.selection,
                physical=False,
                blind=False,
            ),
        ),
    )


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("label")
    p.add_argument("mode", choices=["rtl", "study", "transfer"])
    for k in ("base", "seal", "reference", "selection"):
        p.add_argument(k)
    p.add_argument("--native", nargs=2)
    predict(p.parse_args())
