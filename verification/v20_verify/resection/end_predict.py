"""Use the same eight frames to challenge each earlier, published hypothesis.
No rejected pose may become a proposal, even if it forms an attractive path.
"""

from argparse import ArgumentParser
from pathlib import Path
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "surface"))
from air_review import (
    derive,
    capture,
    sources,
    compare,
    path,
    require,
    measure,
    rot,
    digest,
    airspace,
)
from geometry_v11.v20.resection import ends
from geometry_v11.v20 import hd_evidence


def code():
    return {k.name: digest(k) for k in (Path(ends.__file__), Path(__file__))}


def models(batch, selection, ref, base, native):
    raw = capture(ref, "geometry.json", batch["base"])
    require(
        sources() == raw["source"] == batch["source"]
        and batch["selection"] == raw["selection"]
        and not batch["physical"]
        and raw["mode"] == batch["mode"]
        and batch["review"]
        == {
            k.name: digest(k)
            for k in (Path(airspace.__file__), HERE.parent / "surface" / "air_review.py")
        },
        "changed_model",
    )
    cases, get, images = derive(raw, selection, batch["mode"], raw["selection"], native, base)
    for i, (old, cur, prev) in enumerate(zip(cases, batch["pixels"], raw["pixels"], strict=True)):
        require(prev["hash"] == cur["hash"], "different_measurement")
        cam, src, facets = get(i)
        pair = {}
        if old["primary"]:
            pair["primary"] = old["primary"]
        if (
            old["independent"]
            and src == "measured_floor"
            and prev["primary_reason"] in ("ok", "missing_views")
            and facets != "single_plane_explains_corner"
        ):
            pair["independent"] = old["independent"]
        if cur["admit"]:
            pair["surface"] = cur["branches"]["surface"]
        first = cur["branches"]["preferred"]
        main = next((k for k, v in pair.items() if v == first), None)
        require((not pair and first is None) or main is not None, "model_order")
        yield i, cam, pair, main, images, cur["hash"]


def predict(a):
    rot.cv2.setNumThreads(1)
    batch = capture(a.control, "geometry.json", a.sha)
    frozen = code()
    folder = compare.folder_name(a.target)
    rows = []
    group = []
    triples = []
    for i, cam, pair, main, images, token in models(batch, a.reference, a.source, a.base, a.native):
        proposed = {}
        log = {}
        if pair:
            f = images(i, cam)
            require(rot.fingerprint(f) == token, "unmatched_source")
            ev = hd_evidence.evidence(f, {})
            for key, model in pair.items():
                start = perf_counter()
                trace = {}
                try:
                    b = ends.switch(cam, ev, f, model, trace)
                    reason = "changed"
                except measure.NUMERIC as exc:
                    b = model
                    reason = str(exc)[:64]
                log[key] = dict(
                    reason=reason,
                    dt_ms=round((perf_counter() - start) * 1000, 3),
                    shift_px=trace.get("shift_px"),
                    axis=trace.get("axis"),
                    gates=trace.get("kept"),
                )
                proposed[key] = b
                if b is not model:
                    print("change", i, key, round(trace["shift_px"], 3), flush=True)
            require(rot.fingerprint(f) == token, "modified_pixels")
            del f, ev
        rows.append(
            dict(
                branches=dict(primary=pair.get(main), resection=proposed.get(main)),
                token=token,
                cam=cam,
                choice=main,
                final=proposed,
                previous=pair,
                audit=log,
            )
        )
        group.append(dict(primary=pair, resection=proposed))
        if len(group) == 3:
            terms = {k: path(group, k, cam) for k in group[0]}
            require(terms["primary"] == batch["tracks"][len(triples)]["joint"], "changed_control")
            triples.append(terms)
            group = []
    require(len(triples) == len(batch["tracks"]) and code() == frozen, "unfinished")
    folder.mkdir()
    print(
        "PREDICT",
        a.target,
        rot.write(
            folder / "geometry.json",
            dict(
                source=frozen,
                pixels=rows,
                tracks=triples,
                mode=batch["mode"],
                parent=a.sha,
                physical=False,
                blind=False,
            ),
        ),
    )


if __name__ == "__main__":
    p = ArgumentParser()
    for name in ("target", "control", "sha", "source", "base", "reference"):
        p.add_argument(name)
    p.add_argument("--native", nargs=2)
    predict(p.parse_args())
