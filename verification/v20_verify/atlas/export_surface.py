"""Export a local, rotatable, distorted-optics *synthetic* 720p result only."""

from argparse import ArgumentParser
from pathlib import Path
from hashlib import sha256
import sys
import json
import re

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "faceprint"))
import print_predict as experiment
from print_predict import hd, lp, require, ROOT
from print_grade import checked
import cv2
import numpy as np
from geometry_v11.v20 import atlas, gallery
from udp_contest_v9 import reliable

OUT = ROOT / ".sim_out/v20/review"
PACKAGE = Path(atlas.__file__).parent


def photo(gray):
    ok, blob = cv2.imencode(".png", gray)
    require(ok, "encode")
    return gallery.binary(blob)


def visual(model, seed, frame, cloud, cam):
    old = np.array(seed["left"])
    uv = np.array(model["left"])
    both = np.stack([uv, old, model["right"], seed["right"]])
    lo = np.floor(np.min(both, axis=(0, 1))).astype(int)
    hi = np.ceil(np.max(both, axis=(0, 1))).astype(int)
    pad = int(np.ceil(np.max(hi - lo) * 0.18))
    lo = np.maximum([0, 0], lo - pad)
    hi = np.minimum([1280, 720], hi + pad + 1)
    x, y = lo
    w, h = hi - lo
    sl = np.s_[y : y + h, x : x + w]
    q, conf = frame["disp_q"][sl], frame["conf"][sl]
    mask = reliable(q, conf)
    colors = cv2.applyColorMap(
        np.uint8(np.clip(np.rint(q * (255.0 / 6144)), 0, 255)), cv2.COLORMAP_TURBO
    )
    colors[~mask] = 0
    packed = (q & 8191) | (mask.astype(np.uint16) << 15)
    return dict(
        im=[photo(frame[field][sl]) for field in ["left", "right"]] + [photo(colors)],
        uv=both[[1, 0, 3, 2]] - lo,
        edges=atlas.lines.visible(np.array(model["corners"]), cam),
        q=gallery.binary(packed.astype("<u2").tobytes()),
        x=x,
        y=y,
        w=w,
        h=h,
        single=seed["dims"],
        range=seed["rig_range_mm"],
        angle=cloud.degrees,
        count=len(cloud.code),
        kept=cloud.candidate.sum(),
        pixels=cloud.footprint,
    )


def encode(slot, frames, cam):
    body = checked(slot, cam)
    require(body is not None, "no_qualified_fit")
    data = slot["views"]
    observations, cells = atlas.merge(data, cam, frames)
    report = atlas.stats(cells)
    raw = np.concatenate(
        [
            np.column_stack((o.raw, o.intensity, o.candidate * 1.0, np.full(len(o.code), j)))
            for j, o in enumerate(observations)
        ]
    )
    components = np.column_stack((cells.positions, cells.intensity, cells.observations, cells.face))
    for a in (raw, components):
        require(a.shape[1] == 6 and np.isfinite(a).all(), "invalid_samples")
    views = [
        visual(b, a["model"], f, p, cam)
        for b, a, f, p in zip(data, slot["seeds"], frames, observations, strict=True)
    ]
    return dict(
        views=views,
        metrics=report,
        dims=body["dims"],
        range=body["rig_range_mm"],
        active=gallery.binary(components.astype("<f4").tobytes()),
        raw=gallery.binary(raw.astype("<f4").tobytes()),
    )


def run(name, seal, target):
    file = lp.where(name) / "triad.json"
    require(file.resolve() == file and lp.fingerprint(file) == seal, "wrong_estimate")
    info = lp.generation.read(file)
    require(
        info["synthetic"]
        and not info["physical"]
        and not info["blind"]
        and info["versions"] == experiment.version(),
        "unregistered_data",
    )
    require(re.fullmatch(r"[A-Za-z0-9_]{1,28}", target), "bad_name")
    folder = OUT / target
    require(folder.resolve() == folder and not folder.exists(), "choose_new_folder")
    sessions = []
    seen = []
    for i, group, cam, digest in lp.load(info["raw"], info["source"]):
        require(cam == info["cam"] and digest == info["slots"][i], "wrong_pose")
        if i % 4 == 3:
            continue
        seen.append(group[7].copy())
        seen[-1].flags.writeable = False

        if i % 4 == 2:
            sessions.append(encode(info["poses"][i // 4], seen, cam))
            seen.clear()
    require(len(sessions) == 2 and lp.fingerprint(file) == seal, "incomplete")
    js = (PACKAGE / "surface.js").read_text("utf8")
    html = (PACKAGE / "index.html").read_text("utf8")
    payload = json.dumps(
        hd._plain(dict(cam=info["cam"], sessions=sessions)),
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
    ).replace("<", r"\u003c")
    packed = html.replace("/*LOGIC*/", js).replace("/*RECORDS*/", payload).encode("utf8")
    record = hd._plain(
        dict(
            estimate=seal,
            html=sha256(packed).hexdigest(),
            bytes=len(packed),
            synthetic=True,
            physical=False,
            blind=False,
            poses=6,
            counts=[s["metrics"] for s in sessions],
            code={
                f.name: lp.fingerprint(f)
                for f in [
                    Path(__file__),
                    Path(atlas.__file__),
                    PACKAGE / "index.html",
                    PACKAGE / "surface.js",
                ]
            },
        )
    )
    folder.mkdir(parents=True)
    lp.write(folder / "review.html", packed)
    lp.write(folder / "receipt.json", lp.text(record))
    print("READY", folder, len(packed), record["html"])


if __name__ == "__main__":
    p = ArgumentParser()
    for key in ("name", "seal", "target"):
        p.add_argument(key)
    run(**vars(p.parse_args()))
