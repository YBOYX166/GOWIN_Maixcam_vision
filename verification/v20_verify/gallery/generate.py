"""Export only the twelve synthetic optical groups. No capture path argument."""

from pathlib import Path
from argparse import ArgumentParser
from hashlib import sha256
import sys
import json
import re

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "recover"))
import angles as a
from geometry_v11.v20 import gallery as page
from geometry_v11.v20.cadence import project_views
from udp_contest_v9 import reliable

ROOT = a.rot.d.core.ROOT / ".sim_out" / "v20" / "review"


def build(i, prior):
    group = prior["pixels"][3 * i : 3 * i + 3]
    selected = prior["tracks"][i]["resection"]
    cam = group[0]["cam"]
    a.require(all(r["cam"] == cam for r in group), "mixed_camera")
    projections = project_views([r["final"] for r in group], selected, cam)
    views = []
    for j, (row, proj) in enumerate(zip(group, projections, strict=True)):
        index = i * 3 + j
        f = a.get_frames("native", index, cam, row["token"])[-1]
        q = f["disp_q"]
        v = page._pose(proj, selected["dims"], cam, f["left"], f["right"], q, reliable(q, f["conf"]))
        views.append(v)
        print(index, v["valid"], round(v["move"], 3), flush=True)
        del f, q
    return dict(cam=cam, views=views, kind="rtl")


def generate(name):
    a.require(re.fullmatch("[A-Za-z0-9_-]{1,35}", name) is not None, "invalid_name")
    root = ROOT / name
    a.require(not root.exists(), "review_exists")
    prior = a.sealed("native", a.LOCKS["native"])
    a.require(len(prior["tracks"]) == 4, "missing_sessions")
    sections = [build(i, prior) for i in range(4)]
    html = page._document(sections, True).encode("utf-8")
    report = dict(
        synthetic=True,
        physical=False,
        blind=False,
        poses=12,
        origin=a.LOCKS["native"],
        bytes=len(html),
        html=sha256(html).hexdigest(),
    )
    root.mkdir(parents=True)
    (root / "review.html").write_bytes(html)
    (root / "receipt.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("EXPORTED", root, report)


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("name")
    generate(**vars(p.parse_args()))
