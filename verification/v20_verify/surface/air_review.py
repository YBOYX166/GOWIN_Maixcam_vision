"""Review independent roof candidates for physically occupied clearance.

Only groups with an actual roof proposal are rendered again. The estimator
and correspondence tests are not rerun. No grade or target table is opened.
"""

from argparse import ArgumentParser
from pathlib import Path
from surface_predict import capture, sources, compare, rot, path, policy, require, measure, digest
from geometry_v11.v20 import airspace


def derive(surface, reference, mode, seal, subjects, defaults):
    if mode == "rtl":
        obs = capture(reference, "model.json", seal)["sets"]["rtl"]
        choices = [v for g in obs["groups"] for v in g["models"]] + [obs["empty"]]
        original = capture(defaults, "predictions.json", surface["base"])["rows"]

        def context(i):
            row = original[i]
            return row["cam"], row["primary"]["source"], row["primary"]["facets"]

        def frames(i, cam):
            first, last = subjects
            name = (
                first
                if (compare.folder_name(first) / f"view{i:02d}/receipt.json").is_file()
                else last
            )
            data, manifest, tag = compare.read(name, i)
            require(tag == original[i]["receipt"] and manifest["cam"] == cam, "wrong_native")
            return data

    else:
        baseline = policy.run.read(defaults, surface["base"])
        obs = capture(reference, "selection.json", seal)
        choices = [v for g in obs["groups"] for v in g["models"]]
        plan = list(rot.plan(mode))

        def context(i):
            row = baseline["rows"][i]
            return row["cam"], row["source"], row["facets"]

        def frames(i, cam):
            angles, key, art = plan[i // 3]
            require(cam == rot.sim.camera(key), "wrong_virtual_sensor")
            return rot.optical.prepare(angles[i % 3], cam, art, False)

    return choices, context, frames


def run(a):
    from geometry_v11.v20 import hd

    rot.cv2.setNumThreads(1)
    batch = capture(a.source, "geometry.json", a.seal)
    require(sources() == batch["source"], "surface_changed")
    mode = batch["mode"]
    setups = derive(batch, a.reference, mode, batch["selection"], a.native, a.base)
    choices, context, frames = setups
    root = compare.folder_name(a.target)
    root.mkdir()
    code = {k.name: digest(k) for k in (Path(__file__), Path(airspace.__file__))}
    tracks = []
    group = []
    reviewed = []
    for i, (old, m) in enumerate(zip(batch["pixels"], choices, strict=True)):
        cam, src, facet = context(i)
        branches = old["branches"]
        base = branches["base"]
        require(base == m["guarded"], "changed_anchor")
        options = {}
        if m["primary"]:
            options["primary"] = m["primary"]
        if (
            src == "measured_floor"
            and old["primary_reason"] in ("ok", "missing_views")
            and facet != "single_plane_explains_corner"
            and m["independent"]
        ):
            options["independent"] = m["independent"]
        target = branches["surface"]
        support = {}
        if target:
            f = frames(i, cam)
            require(rot.fingerprint(f) == old["hash"], "input_mismatch")
            try:
                ev = hd.hd_evidence.evidence(f, {})
                support = airspace.verify(cam, target, ev)
                del ev
            except measure.NUMERIC as error:
                support = dict(veto=str(error)[:72])
            del f
        accept = target is not None and "veto" not in support
        if accept:
            try:
                airspace.credible(target, old["trace"], base)
            except measure.NUMERIC as error:
                support["veto"] = str(error)[:72]
                accept = False
        approved = target if accept and old["admit"] else None
        branches = dict(
            base=base,
            surface=target if accept else None,
            preferred=approved or base,
            rescue=base or approved,
        )
        record = {k: {k: v} if v else {} for k, v in branches.items()}
        record["pair"] = dict(options)
        if approved:
            options["surface"] = approved
        record["joint"] = options
        if "veto" in support:
            print("refused", i, support["veto"])
        reviewed.append(
            dict(hash=old["hash"], branches=branches, admit=bool(approved), proof=support)
        )
        group.append(record)
        if len(group) == 3:
            tracks.append({k: path(group, k, cam) for k in record})
            require(tracks[-1]["pair"] == batch["tracks"][len(tracks) - 1]["pair"], "anchor_changed")
            group = []
    require(
        sources() == batch["source"]
        and len(tracks) == len(batch["tracks"])
        and all(code[k.name] == digest(k) for k in (Path(__file__), Path(airspace.__file__))),
        "mixed_review",
    )
    print(
        "PREDICT",
        a.target,
        rot.write(
            root / "geometry.json",
            dict(
                pixels=reviewed,
                tracks=tracks,
                mode=mode,
                source=batch["source"],
                review=code,
                base=a.seal,
                selection=batch["selection"],
                physical=False,
                blind=False,
            ),
        ),
    )


if __name__ == "__main__":
    p = ArgumentParser()
    for key in ("target", "source", "seal", "base", "reference"):
        p.add_argument(key)
    p.add_argument("--native", nargs=2)
    run(p.parse_args())
