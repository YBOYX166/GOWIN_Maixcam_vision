"""Challenge missing HD poses using two previously accepted optical observations.

Input snapshots contain only the ungraded geometric output. The scene generator
is used exclusively to recover raw bytes with the original fingerprint.
"""

from argparse import ArgumentParser
from pathlib import Path
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "resection"))
import end_predict as initial
from end_predict import capture, compare, require, rot, digest, measure
from geometry_v11.v20 import recover, association, hd

LOCKS = {
    "study": "7b4f8e8e02cfad7e75d8f460b63bb16d4a905ca3a9b0e71b4eccea4e0fd3fd4b",
    "transfer": "7a74efba508ac868a16f98e9f72029748977cac830d6ebc670757b34b64917ce",
    "native": "859b48d2d318315542dae45c15ffdfdf31a79960e87fb7860f10c7c947abaa89",
}


def code():
    files = [
        Path(recover.__file__),
        Path(initial.__file__),
        Path(association.__file__),
        Path(__file__),
    ]
    for sub in ("joint", "quality", "optics", "v19", "v20"):
        files += list((Path(recover.__file__).parents[2] / sub).glob("*.py"))
    return rot.sources(*files)


def sealed(name, seal):
    require(name in LOCKS, "unknown_trial")
    prior = capture("limb_" + name, "geometry.json", seal)
    rows = prior["pixels"]
    needed = 13 if name == "native" else 66
    require(
        len(rows) == needed
        and len(prior["tracks"]) == needed // 3
        and prior["mode"] == ("rtl" if name == "native" else name)
        and len({r["token"] for r in rows}) == needed
        and prior["source"] == initial.code(),
        "wrong_ungraded_inputs",
    )
    return prior


def get_frames(batch, index, cam, token):
    if batch == "native":
        key = f"view{index:02d}"
        batch_name = next(
            g
            for g in ("center_near", "center_far")
            if (compare.folder_name(g) / key / "receipt.json").exists()
        )
        f, recipe, _ = compare.read(batch_name, index)
        require(recipe["cam"] == cam, "different_camera")
    else:
        trio, kind, art = list(rot.plan(batch))[index // 3]
        require(rot.sim.camera(kind) == cam, "wrong_camera")
        f = rot.optical.prepare(trio[index % 3], cam, art, False)
    require(rot.fingerprint(f) == token, "unknown_pixels")
    return f


def result(matrix, cam, fixed):
    try:
        return association.resolve(matrix, cam, confirmed=True, fixed=fixed)
    except measure.NUMERIC as exc:
        return dict(compatible=False, reason=str(exc)[:88])


def challenge(source, slots, idx, trace):
    absent = [j for j, r in enumerate(slots) if not r["final"]]
    require(len(absent) == 1, "two_independent_views_needed")
    j = absent[0]
    samples = [r["branches"]["resection"] for r in slots if r["final"]]
    cam = slots[j]["cam"]
    trace["slot"] = j
    recover.reference(samples, cam)
    raw = get_frames(source, idx + j, cam, slots[j]["token"])
    t = perf_counter()
    try:
        answer = recover.recover(raw, cam, samples, confirmed=True, fixed=True, trace=trace)
    finally:
        trace["ms"] = round(1000.0 * (perf_counter() - t), 2)
        require(rot.fingerprint(raw) == slots[j]["token"], "changed_observation")
    items = [r["final"] for r in slots]
    items[j] = {"recovered": answer}
    joint = result(items, cam, True)
    require(joint["compatible"], joint.get("reason", "joint_check_failed"))
    return answer, joint


def run(source, label):
    rot.cv2.setNumThreads(1)
    version = code()
    before = sealed(source, LOCKS[source])
    p = compare.folder_name(label)
    require(not p.exists(), "output_exists")
    rows = before["pixels"]
    singles = [
        dict(single=r["branches"]["resection"], assisted=r["branches"]["resection"]) for r in rows
    ]
    tracks = []
    for i, item in enumerate(before["tracks"]):
        group = rows[3 * i : 3 * i + 3]
        cam = group[0]["cam"]
        require(all(r["cam"] == cam for r in group), "station_change")
        matrix = [r["final"] for r in group]
        control = result(matrix, cam, False)
        require(control == item["resection"], "changed_reference")
        fixed = result(matrix, cam, True)
        audit = dict(reason="no_refit")
        assisted = fixed
        if sum(bool(x) for x in matrix) == 2:
            try:
                new, joint = challenge(source, group, 3 * i, audit)
                assisted = joint
                singles[3 * i + audit["slot"]]["assisted"] = new
                audit["reason"] = "ok"
            except measure.NUMERIC as ex:
                audit["reason"] = str(ex)[:88]
            print(
                i,
                audit.get("reason"),
                [(round(t["yaw_deg"]), t["top"], t["facets"]) for t in audit.get("search", [])],
                flush=True,
            )
        tracks.append(dict(free=control, pivot=fixed, assisted=assisted, trace=audit))
    require(version == code(), "changed_source")
    p.mkdir()
    print(
        "PREDICT",
        label,
        rot.write(
            p / "recovery.json",
            hd._plain(
                dict(
                    source=source,
                    parent=LOCKS[source],
                    version=version,
                    singles=singles,
                    tracks=tracks,
                    physical=False,
                    synthetic=True,
                    blind=False,
                    accuracy_verified=False,
                )
            ),
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("source", choices=tuple(LOCKS))
    parser.add_argument("label")
    run(**vars(parser.parse_args()))
