"""Opt-in equivalent search for the measured-floor wall branch.

Pass candidates as the extra source for track_seed.pairs. Only orientations
of the same triple can prune each other. Final fit, witness, competing-solids
veto and dense fold continue to run in the original selector.
"""
from ... import field_corner, measure
from ...joint import facets, uprights
from ...v19 import cold_groups, cold_sides
from ...v19.work_cut import uninterrupted
from . import rim_seed


def _best(chart, eyes, columns, mode, merit, profile, height, checkpoint):
    """One triple, same seven angles and strict tie order as rim_seed."""
    edge = cold_sides.boundary if hasattr(chart, "cold_rims") else facets.boundary
    best = None
    for seed in rim_seed.orientations(chart, columns, mode, profile):
        checkpoint("rim_angle")
        try:
            # Contact has 33 rows vs up to 101 for the roof. Neither scan
            # depends on the other's winner. Both must strictly exceed .18.
            foot, y0 = edge(chart, eyes, seed, height, False)
            if foot <= .18:
                continue
            # Both boundary responses and outline score are in [0,1].
            # Use the same product order and a slack ceiling (1.16 > 1.15).
            # Only prune angles *within* this triple, never another solid.
            if best is not None and merit * (foot * 1.16**2) < best[0]:
                continue
            roof, y1 = edge(chart, eyes, seed, height, True)
            if not min(roof, foot) > .18:
                continue
            if best is not None and merit * (roof * foot * 1.16**2) < best[0]:
                continue
            local = field_corner.Chart((chart.n, y0), chart.cam)
            box = local.box(seed, y0-y1)
            outline = facets.outlines(chart, eyes, box)
            score = merit * (roof * foot * (.15 + outline["score"])**2)
            if best is None or score > best[0]:
                best = score, seed, box, outline
        except measure.NUMERIC:
            continue
    return best


def candidates(chart, eyes, columns, *, checkpoint=uninterrupted):
    """Drop-in extra source. Reuse v19's grouped scoring and voting order."""
    modes = cold_groups.modes(columns) if type(columns) is uprights.Columns else columns.modes()
    for mode in modes:
        checkpoint("rim_mode")
        x0, x1 = mode.span
        try:
            peaks = rim_seed.transitions(chart, eyes, columns, mode)
            # Both ends of a surviving triple must come from these peaks.
            # Otherwise keep the entire 16-place ranking before filtering.
            if not any(x <= x0+11. for x, _ in peaks) or not any(x >= x1-11. for x, _ in peaks):
                continue
            triples = cold_groups.triples(chart, columns, mode, peaks)
        except measure.NUMERIC:
            continue
        accepted = 0
        for merit, profile, height in triples:
            if profile.left > x0+11. or profile.right < x1-11.:
                continue
            best = _best(chart, eyes, columns, mode, merit, profile, height, checkpoint)
            if best is not None:
                yield best
                accepted += 1
                if accepted == 3:
                    break
