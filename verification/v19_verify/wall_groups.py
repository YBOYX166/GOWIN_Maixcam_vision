"""Independent, synthetic-only study of disjoint wall assignment.

The production partitioner rejects a scene if any one surface loses too
many cells, even if those cells cannot compete for a parcel observation.
Here only an isolated *single* wall that fails that exact check may be
set aside. All image, visibility, context and support checks still see
the entire original scene. No live I/O, measurement release or setup code.
"""
from dataclasses import dataclass
from itertools import combinations

from dev_roll import cv2, np
from udp_contest_v9 import DTYPE
from geometry_v11 import burst, measure, panels
from geometry_v11.joint import current, facets, lines, uprights
from geometry_v11.optics import bootstrap, native
from geometry_v11.panels import need
from geometry_v11.quality import solid_evidence, visibility
from geometry_v11.v19 import acquire, discover_planes as walls, track_seed


@dataclass(frozen=True)
class Nomination:
    chart: object
    faces: tuple
    # Indices into the *unchanged* native tile observations, never pixels
    # to remove. The footprint must still be disjoint from the final model.
    remote: tuple
    initial_count: int


def components(uv, hypotheses):
    """Exact candidate eligibility on native samples in walls.partition.

    Restricting a group must never make a sample available to a different
    group. Check overlap on the actual supports before any re-assignment.
    """
    x, y = (uv//8).T
    allowed = []
    for ids, _ in hypotheses:
        region = np.zeros((60, 80), "u1")
        region[y[ids], x[ids]] = 1
        area = cv2.dilate(region, np.ones((9, 9), "u1"))
        allowed.append(area[y, x].astype(bool))
    pending = set(range(len(allowed)))
    while pending:
        first = min(pending)
        members = {first}
        pending.remove(first)
        eligible = allowed[first].copy()
        while True:
            more = {i for i in pending if np.any(allowed[i] & eligible)}
            if not more:
                break
            for i in more:
                eligible |= allowed[i]
            members |= more
            pending -= more
        yield tuple(sorted(members)), np.flatnonzero(eligible)


def combinations_with_chart(faces, cam):
    for i, j in combinations(range(len(faces)), 2):
        try:
            chart = walls.upright(faces[i], faces[j], cam)
        except measure.NUMERIC:
            continue
        yield (i, j), chart


def apart(target, remote, cam):
    """Reject if either projection or depth interval might overlap.

    Use the entire eligibility neighbourhood of the failed component, not
    just its best cells. Keep one partition radius clear in each camera.
    Reserve the association residual on both sides of the depth gap.
    """
    f = cam["fx"]*cam["baseline_mm"]
    for cloud in (target, remote):
        need(len(cloud) and np.isfinite(cloud).all() and (cloud[:, 2] > 0).all(),
             "invalid_extent")
    need(f/target[:, 2].max()-f/remote[:, 2].min() > 2*.35, "unseparated_depth")
    for eye in (0, 1):
        a = panels.project(target, cam, eye)
        b = panels.project(remote, cam, eye)
        gap = np.maximum(a.min(0)-b.max(0), b.min(0)-a.max(0))
        need(gap.max() > 4*8, "overlapping_context")


def assign(uv, rays, d, hypotheses, ev, cam):
    """Pure candidate grouping, insufficient for measuring a cuboid."""
    need(2 <= len(hypotheses) <= 12, "unresolved_uprights")
    try:
        faces = walls.partition(hypotheses, uv, rays, d, ev, cam)
    except ValueError as exc:
        if str(exc) != "unsupported_secondary":
            raise
    else:
        options = list(combinations_with_chart(faces, cam))
        need(len(options) == 1, "unresolved_uprights")
        ij, chart = options[0]
        return Nomination(chart, tuple(faces[i] for i in ij), (), len(faces))

    original = [face for _, face in hypotheses]
    faces = list(original)
    owner, failed = {}, {}
    for k, (group, footprint) in enumerate(components(uv, hypotheses)):
        owner.update((i, k) for i in group)
        try:
            fit = walls.partition([hypotheses[i] for i in group], uv, rays, d, ev, cam)
        except ValueError as exc:
            if len(group) != 1 or str(exc) != "unsupported_secondary":
                raise
            failed[group[0]] = footprint
        else:
            for i, face in zip(group, fit, strict=True):
                faces[i] = face
    need(failed, "nonlocal_failure")
    # An apparent corner involving even the failed wall precludes rescue.
    # Never bypass a second valid object or choose the largest or nearest.
    options = list(combinations_with_chart(faces, cam))
    need(len(options) == 1, "unresolved_uprights")
    ij, chart = options[0]
    i, j = ij
    need(i not in failed and j not in failed and owner[i] == owner[j], "separate_surfaces")
    need(all(pair == ij for pair, _ in combinations_with_chart(original, cam)),
         "competing_initial_pair")
    target = np.concatenate([faces[i].xyz, faces[j].xyz])
    fb = cam["fx"]*cam["baseline_mm"]
    for ids in failed.values():
        apart(target, rays[ids]*(fb/d[ids, None]), cam)
    return Nomination(chart, (faces[i], faces[j]), tuple(failed.values()), len(faces))


def nominate(ev, cam):
    uv, rays, d = walls.tiles(ev, cam)
    hypotheses = []
    for group in walls.candidates(uv, rays, d):
        try:
            face = walls.confirm(group, uv, rays, d, ev, cam)
        except measure.NUMERIC:
            continue
        hypotheses.append((group, face))
    selected = assign(uv, rays, d, hypotheses, ev, cam)
    fb = cam["fx"]*cam["baseline_mm"]
    remote = [rays[ids]*(fb/d[ids, None]) for ids in selected.remote]
    return selected, remote


def inspect_synthetic(frames, cam):
    """Exercise the original downstream gates on a static synthetic VGA burst.

    This isolated study has neither live certificates nor current-frame
    challenges, so its return value contains no pose or publishable size.
    """
    need(len(frames) == 8 and all(f.dtype == DTYPE and f.shape == (480, 640)
         and not f.flags.writeable for f in frames), "immutable_synthetic_frames")
    images = [(f["raw_left"].copy(), f["raw_right"].copy()) for f in frames]
    need(burst.check(images) <= 1., "moved_surface")
    for eye in (0, 1):
        need(all(not np.array_equal(a[eye], b[eye]) for a, b in combinations(images, 2)),
             "repeated_eye")
    ev = native.Evidence(frames)
    choice, remote = nominate(ev, cam)
    # Same unmasked observations as discover_planes.find. No point from
    # another component is deleted, including the failed background.
    chart, (a, b) = choice.chart, choice.faces
    q, mask = ev.observed
    columns = uprights.accumulate(chart, q, mask)
    hits = []
    for row in facets.hypotheses(chart, ev.eyes, columns):
        try:
            walls.association(row[2], a, b, cam)
            hits.append(bootstrap.evaluate(chart, q, mask, ev.eyes, columns, row))
        except measure.NUMERIC:
            continue
    model, proof, work = track_seed.adjudicate(hits, frames, cam)
    walls.association(model, a, b, cam)
    vertices = np.asarray(model["corners"])
    need(lines.facing(vertices, cam)[0, 1:].all(), "both_eyes_required")
    for other in remote:
        apart(vertices, other, cam)
    proposal = dict(model, method="facets")
    engine = current.Refit(chart, ev.eyes, q, mask, proposal)
    trace = {}
    acquire.half_check(trace, ev, engine)
    need({1, 2} <= {r["face"] for r in trace["half_check"]}, "no_independent_wall_halves")
    visibility.check(frames, cam, proposal)
    solid_evidence.check(proposal, cam, ev.eyes, ev.observed, refit=engine)
    return dict(initial=choice.initial_count, remote=len(remote), witnessed=work["witnessed"],
                flat_gain_px=float(proof["flat_test"]["gain_px"]),
                half_checks=len(trace["half_check"]), synthetic=True, published=False)
