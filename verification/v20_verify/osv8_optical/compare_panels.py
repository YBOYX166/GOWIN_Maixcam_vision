"""Panel-only replay of the fixed synthetic print controls. No depth model."""
from argparse import ArgumentParser
import gc
from hashlib import sha256
import json
import sys

if __package__:
    from . import compare_prints as base, panel_links
else:
    import compare_prints as base
    import panel_links

walk = base.walk


def _one(cal, eyes, tier, case):
    raw = base._render(cal, eyes, tier, case)
    rect, valid = walk.intake.reader.corrected(raw)
    del raw

    def stamp():
        base.need(not rect.flags.writeable and not valid.flags.writeable, "writable_pixels")
        return sha256(rect).digest(), sha256(valid).digest()

    before = stamp()
    base.cv.setRNGSeed(0)
    result = base._summarize(panel_links.inspect_panels(rect, valid))
    base.need(before == stamp(), "inspector_changed_pixels")
    return dict(tier_mm=tier, case=case, panel=result)


def _score(rows):
    # Nominal angular separation stratifies support only. The panel inspector
    # does not estimate an angle. This step runs after all ten predictions.
    groups = {}
    for row in rows:
        for (i, j), yes in zip(base.prints.PAIRS, row["panel"]["supported"], strict=True):
            turn = abs(walk.HEADINGS[j-1]-walk.HEADINGS[i-1])
            groups.setdefault(turn, []).append(yes)
    return dict(sets=len(rows), attempted_pairs=3*len(rows),
                supported_pairs=sum(r["panel"]["supported_pairs"] for r in rows),
                consistent_cycles=sum(r["panel"]["cycle"] == "consistent" for r in rows),
                by_turn=[dict(turn_deg=k, attempted_pairs=len(v), supported_pairs=sum(v))
                         for k, v in sorted(groups.items())])


def main(argv=None):
    ArgumentParser(description=__doc__, allow_abbrev=False).parse_args(argv)
    base.cv.setNumThreads(1)
    base.cv.ocl.setUseOpenCL(False)
    cal = walk.grid._camera()
    walk.grid.cp.validated_camera(cal)
    eyes = tuple(walk.Eye(cal, i) for i in (0, 1))
    rows = []
    for tier in base.TIERS:
        for case in base.CASES:
            rows.append(_one(cal, eyes, tier, case))
            gc.collect()
            print(tier, case, "panel", rows[-1]["panel"]["supported_pairs"], file=sys.stderr, flush=True)
    return dict(walk.FLAGS, schema="osv8_synthetic_panels_v1", advisory_only=True,
                model_replayed=False, discovery_frames=4, challenge_frames=4,
                pair_order=list(map(list, base.prints.PAIRS)), results=rows,
                normal=_score([r for r in rows if r["case"] == "normal"]),
                identity_counterexamples=_score([r for r in rows if r["case"] == base.CASES[1]]),
                no_common_print=_score([r for r in rows if r["case"] in base.NEGATIVES]))


if __name__ == "__main__":
    print(json.dumps(main(), allow_nan=False, separators=(",", ":")))
