"""Independent static visits through a distorted stereo pair and warp32.
The diagnostic input is synthetic. No registered station or fake chronology.
"""

from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace

import optics_run as generation
from optics_run import np, require, core, where, read, text, write, fingerprint
from geometry_v11 import measure
from geometry_v11.v20 import wire, link, association, hd, hd_probe, joint_turns
from udp_contest_v9 import reliable

ARMS = ("surface", "panel")
ROOT = core.ROOT
PKG = ROOT / "software/host_pc/geometry_v11"


def sources():
    paths = [Path(__file__), PKG.parent / "udp_contest_v9.py"]
    for label in ("", "joint", "v19", "field_lab", "quality", "optics", "v20", "v20/resection"):
        paths.extend((PKG / label).glob("*.py"))
    return {str(path.relative_to(ROOT).as_posix()): fingerprint(path) for path in sorted(paths)}


def optics(ref):
    view = ref.optics
    l, r = np.array(view["P1"]), np.array(view["P2"])
    require(
        np.isclose(r[0, 3], -r[0, 0] * view["baseline_mm"])
        and l.shape == r.shape == (3, 4)
        and view["size"] == [1280, 720],
        "camera mismatch",
    )
    return hd_probe.camera(
        dict(
            fx=l[0, 0],
            fy=l[1, 1],
            cx=l[0, 2],
            cy=l[1, 2],
            d_cx=l[0, 2] - r[0, 2],
            baseline_mm=view["baseline_mm"],
            width=1280,
            height=720,
        ),
        require_hd=True,
    )


def load(name, sha):
    root, _, ref = generation.check(name)
    log = root / "receipts.json"
    require(fingerprint(log) == sha, "different inputs")
    docs = read(log)
    require(
        docs["initial"] == fingerprint(root / "start.json") and len(docs["slots"]) == 8,
        "partial inputs",
    )
    cam = optics(ref)
    for i, tag in enumerate(docs["slots"]):
        dest = generation.slot(root, i)
        generation.validate_log(dest)
        row = dest / "seal.json"
        require(
            fingerprint(row) == tag and read(row)["files"] == generation.seal(dest),
            "changed exposure",
        )
        f = np.frombuffer((dest / "stream.bin").read_bytes(), wire.DTYPE).reshape(11, 720, 1280)
        yield i, tuple(f), cam, tag


def offer(frames, cam, arm):
    require(len(frames) == 11 and all(not f.flags.writeable for f in frames), "burst")
    burst = tuple(
        SimpleNamespace(pixels=raw, seq=i + 1, tick=i * 648000) for i, raw in enumerate(frames[:8])
    )
    result = link.reconstruct(burst, cam, 0, solver=arm)
    options = {}
    live = {}
    primary = None
    for opt in result.options:
        row = []
        for challenge in frames[8:]:
            q = challenge["disp_q"]
            verdict = opt.probe(q, reliable(q, challenge["conf"] & wire.CONF_LIVE))
            row.append(verdict["reason"] if not verdict["ok"] else "ok")
        live[opt.name] = row
        if opt.box is result.box:
            primary = opt.name
        if all(s == "ok" for s in row):
            options[opt.name] = joint_turns.checked(opt, cam)
    audit = result.audit
    require((result.box is None and not options) or primary is not None, "anchor_missing")
    if primary not in options:
        options = {}
    else:
        require(
            audit.get("visibility") == "checked"
            and audit.get("reason") == "ok"
            and audit.get("accuracy_verified") is False
            and audit.get("used_reference") is False,
            "non_optical",
        )
    return dict(
        model=options.get(primary),
        fit=result.box,
        reason=audit.get("reason"),
        options=options,
        anchor=primary,
        live=live,
        fit_ms=round(result.processing_ms, 3),
        details={
            k: audit.get(k)
            for k in (
                "solver",
                "initial_reason",
                "surface_reason",
                "facets",
                "top",
                "combined",
                "panel",
                "floor",
            )
        },
    )


def joint(group, arm, cam, fixed):
    try:
        return association.resolve(
            [v[arm]["options"] for v in group], cam, confirmed=True, fixed=fixed
        )
    except measure.NUMERIC as exc:
        return dict(compatible=False, reason=str(exc)[:72])


def predict(name, sha, experiment):
    root = where(experiment)
    root.mkdir()
    lock = sources()
    rows = []
    combined = []
    cam = None
    for i, frames, new_cam, token in load(name, sha):
        require(cam is None or new_cam == cam, "calibration_changed")
        cam = new_cam
        row = {arm: offer(frames, cam, arm) for arm in ARMS}
        rows.append(row)
        row["slot"] = token
        print(
            "visit",
            i,
            [(k, row[k]["reason"], row[k]["anchor"], bool(row[k]["model"])) for k in ARMS],
            flush=True,
        )
        del frames
        if i % 4 == 2:
            bundle = {
                arm: dict(
                    free=joint(rows[-3:], arm, cam, False), pivot=joint(rows[-3:], arm, cam, True)
                )
                for arm in ARMS
            }
            combined.append(bundle)
    require(lock == sources() and len(rows) == 8 and len(combined) == 2, "incomplete_result")
    manifest = hd._plain(
        dict(
            synthetic=True,
            physical=False,
            calibrated_station=False,
            blind=False,
            instrument=sha,
            sources=lock,
            cam=cam,
            poses=rows,
            sets=combined,
        )
    )
    write(root / "measure.json", text(manifest))
    print("PREDICT", experiment, fingerprint(root / "measure.json"), flush=True)


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("raw")
    p.add_argument("seal")
    p.add_argument("result")
    a = p.parse_args()
    predict(a.raw, a.seal, a.result)
