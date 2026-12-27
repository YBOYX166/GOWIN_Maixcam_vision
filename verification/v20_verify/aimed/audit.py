"""Forecast only. No pixels, labels, names, timing claims or changed poses on disk."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vantage"))
import survey


def run(roll):
    rows = list(survey.records(roll))
    from geometry_v11 import measure
    from geometry_v11.panels import need
    from geometry_v11.optics.projective import Pose
    from geometry_v11.quality.replicate import Measurement
    from geometry_v11.v20 import aimed, tour
    import numpy as np

    count, ms, width = Counter(), [], []
    need(len(rows) == {"e97": 27, "hd": 21}[roll], "missing_development_data")
    for model, cam in rows:
        if not model or "dims" not in model:
            count["missing"] += 1
            continue
        need(model["accuracy_verified"] is False, "bad_input")
        pts = model["corners"]
        base = measure.geometry(model["dims"], pts, cam, model["xyz"])
        need(
            all(
                np.allclose(base[k], model[k])
                for k in ("rig_range_mm", "volume_cm3", "dims", "xyz", "corners")
            ),
            "changed_geometry",
        )
        p = Pose.read(pts, cam)
        order = [1, 2, 0] if p.side[1] >= p.side[2] else [2, 1, 0]
        v = p.center - [cam["baseline_mm"] * 0.5, 0.0, 0.0]
        sample = Measurement(
            tuple(model["dims"]), tuple(np.abs(p.axes[order] @ v) / np.linalg.norm(v)), np.linalg.norm(v)
        )
        need(sample.spans[0] >= sample.spans[1], "unsorted")
        count["coordinates"] += 1
        ok = True
        try:
            aimed.check_view(pts, cam, sample)
        except ValueError as exc:
            need(str(exc) in ("aim_outside", "aim_two_walls", "aim_support"), "malformed_view")
            count[str(exc)] += 1
            ok = False
        before = perf_counter()
        arc = tour.Arc(pts, cam, [sample])
        new = aimed.choose(arc)
        ms.append(1000 * (perf_counter() - before))
        old = tour._recommend(arc)
        old_ok = bool(old and old["future_opening"])
        count["next_two_5"] += int(old_ok)
        count["next_two_feedback"] += int(new is not None)
        if old_ok:
            need(new and new.tolerance == 5, "lost_broad_route")
        if ok:
            count["first_meets_geometry"] += 1
            count["all_5"] += int(old_ok)
            count["all_feedback"] += int(new is not None)
            if new:
                width.append(min(new.face_px, new.final_px))
    print(roll, len(rows), dict(count))
    print(
        "plan p50 p95 ms",
        np.round(np.percentile(ms, [50, 95]), 2).tolist(),
        "narrower planned wall min / median px",
        [min(width), float(np.median(width))] if width else [],
    )


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("roll", choices=("hd", "e97"))
    run(parser.parse_args().roll)
