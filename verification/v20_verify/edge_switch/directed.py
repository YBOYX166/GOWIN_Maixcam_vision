"""Replay first01's print matcher on its own ungraded E97 geometry.

Only the original ordered direct pairs were sealed. Recover directions in
memory, requiring every pair to reproduce before testing any triangle.
Matching artwork does not prove object identity. No estimator or export.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
import importlib.util
from itertools import combinations
import json
import os
from pathlib import Path
import sys

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("edge_switch_coverage", HERE / "coverage.py")
cov = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cov)
faces, need, np = cov.faces, cov.need, cov.np
faces.cv2.setNumThreads(1)


@dataclass(frozen=True, repr=False)
class Track(faces.Local):
    """One switched edge with a resolved, parallel opposite edge.

    All tuple fields are indexed by the same three visits. Each mapping
    sends the first visit's eight vertices into that visit. Wall corners
    and both edge endpoints follow the same material coordinates, even on
    a quarter turn. axis indexes the measured separation in view.size.
    """
    visits: tuple
    maps: tuple
    walls: tuple
    edge: tuple
    opposite: tuple
    roles: tuple
    opposite_roles: tuple
    axis: tuple
    exclusive_wall: bool


@dataclass(frozen=True, repr=False)
class Selection(faces.Local):
    keys: tuple         # link.i and link.j index this tuple, including refusals
    views: dict         # views[track.visits[k]].uv[eye, vertex] in VGA pixels
    links: tuple        # signed links and match metadata only
    tracks: tuple       # one record per eligible switched edge, not per object
    report: dict        # the only public output


@dataclass(frozen=True, repr=False)
class _Prints(faces.Local):
    faces: tuple


def _prints(frames, model, cam):
    # Exactly the appearance branch of registration.visit.observe. No fit
    # (middle four) or held challenge (left last, right first) exposures.
    from geometry_v11.optics import projective

    def mean(samples, eye):
        field = sum(f[eye].astype("f") for f in samples)
        field /= len(samples)
        field.flags.writeable = False
        return field

    points = projective.Pose.read(model["corners"], cam).points()
    return _Prints(faces.extract(mean(frames[:2], "left"), mean(frames[6:], "right"),
                                 points, cam))


def _bind(keys, links, expected):
    actual = [[keys[p.i], keys[p.j]] for p in links]
    need(actual == expected, "direct_graph_drift")


def _graph(views, keys, links):
    need(len(set(keys)) == len(keys) and set(views) <= set(keys), "invalid_roster")
    graph, neighbors = {}, defaultdict(set)
    for link in links:
        i, j = link.i, link.j
        need(0 <= i < j < len(keys) and (i, j) not in graph and link.patches
             and keys[i] in views and keys[j] in views, "invalid_direct_link")
        a, b = views[keys[i]], views[keys[j]]
        panels = set()
        for match in link.patches:
            x, y = frozenset(match.first), frozenset(match.second)
            need(x in a.planes and y in b.planes, "invisible_panel")
            left, roof = a.planes[x]
            right, other = b.planes[y]
            need(roof == other and match.first == left and
                 any(match.second == right[k:] + right[:k] for k in range(4 if roof else 1))
                 and faces.permutation(match) == (link.order, link.mapping), "invalid_direction")
            panels.add(x)
            neighbors[i, x].add(j)
            neighbors[j, y].add(i)
        graph[i, j] = (link.mapping, panels)
    return graph, neighbors


def _track(visits, local, maps, walls, edge, exclusive):
    # Use the XOR of the two in-plane bits minus the tangent bit. This
    # pairs equal endpoint coordinates, unlike walking around a perimeter.
    opposite, roles, others, axes = [], [], [], []
    for v, wall, (a, b) in zip(local, walls, edge, strict=True):
        bit = (wall[0] ^ wall[2]) ^ (a ^ b)
        need(bit in (1, 2, 4), "invalid_span_axis")
        across = (a ^ bit, b ^ bit)
        kind, ok = cov.role(v, wall, a, b)
        other, ready = cov.role(v, wall, *across)
        if not (ok and ready):
            return None
        opposite.append(across)
        roles.append(kind)
        others.append(other)
        axes.append(bit.bit_length() - 1)
    need(set(roles) == {"fold", "outline"}, "no_switch")
    return Track(visits, maps, walls, edge, tuple(opposite), tuple(roles), tuple(others),
                 tuple(axes), exclusive)


def select(views, keys, links):
    """Use all three direct print witnesses. A different panel cannot vote."""
    graph, neighbors = _graph(views, keys, links)
    stages = ("triangle", "closed_maps", "common_roof", "common_wall", "switched",
              "resolved", "opposite_supported", "both_switched", "rigid_resolved",
              "rigid_opposite_supported", "rigid_both_switched", "exclusive_wall_supported")
    totals, seen, tracks = Counter(), defaultdict(set), []
    for ids in combinations(range(len(keys)), 3):
        pairs = tuple(combinations(ids, 2))
        if not all(pair in graph for pair in pairs):
            continue
        visits = tuple(keys[i] for i in ids)
        local = tuple(views[k] for k in visits)
        (p, ab), (q, ac), (r, bc) = (graph[pair] for pair in pairs)
        passed = {"triangle"}
        if tuple(r[j] for j in p) == q:
            passed.add("closed_maps")
            maps = (tuple(range(8)), p, q)
            rigid = cov.compatible(local, maps)
            for x in sorted(ab & ac, key=sorted):
                if frozenset(p[j] for j in x) not in bc:
                    continue
                face, roof = local[0].planes[x]
                if roof:
                    passed.add("common_roof")
                    continue
                passed.add("common_wall")
                raw, resolved, pair = cov.switches(local, face, maps)
                for stage, ok in (("switched", raw), ("resolved", resolved),
                                  ("opposite_supported", pair), ("both_switched", pair == 2),
                                  ("rigid_resolved", rigid and resolved)):
                    if ok:
                        passed.add(stage)
                if not (rigid and pair):
                    continue
                passed.add("rigid_opposite_supported")
                if pair == 2:
                    passed.add("rigid_both_switched")
                walls = tuple(tuple(m[j] for j in face) for m in maps)
                # Flag competition even from a fourth view outside any clique.
                exclusive = all(neighbors[i, frozenset(w)] == set(ids) - {i}
                                for i, w in zip(ids, walls, strict=True))
                if exclusive:
                    passed.add("exclusive_wall_supported")
                ready = [_track(visits, local, maps, walls, e, exclusive) for e in sorted(resolved)]
                need(sum(t is not None for t in ready) >= pair, "missing_opposite")
                tracks.extend(t for t in ready if t is not None)
        for stage in passed:
            totals[stage] += 1
            seen[stage].update(visits)
    spans = {(t.visits, frozenset(t.walls[0]), frozenset((frozenset(t.edge[0]),
                                                        frozenset(t.opposite[0])))) for t in tracks}
    report = dict(direct_pairs=len(links), strip_px=cov.STRIP,
                  triangles={s: totals[s] for s in stages}, visits={s: len(seen[s]) for s in stages},
                  directed_edges=len(tracks), distinct_opposite_pairs=len(spans),
                  height_edges=sum(t.axis[0] == 0 for t in tracks),
                  horizontal_span_edges=sum(t.axis[0] != 0 for t in tracks),
                  exclusive_wall_edges=sum(t.exclusive_wall for t in tracks),
                  physical_identity=False, publishable=False, accuracy_verified=False,
                  next_step="test_panel_boundary" if tracks else "stop")
    return Selection(tuple(keys), views, tuple(links), tuple(tracks), report)


def _guard(stream, first):
    # Only the loaded replay dependencies, never enumerate prediction trees
    # or import scoring code to check a version.
    need(stream.ungraded() and not any(name.split(".")[-1].startswith(("grade_", "score_"))
                                      for name in sys.modules)
         and not {"score", "field_lab_score", "grade", "joint_score"} & set(sys.modules),
         "mixed_process")
    need(np.__version__ == first["implementation"] == "2.0.2"
         and faces.cv2.__version__ == first["opencv"] == "4.10.0"
         and faces.cv2.getNumThreads() == 1, "different_environment")
    for module in (stream, stream.d, stream.tr, stream.tr.archive, stream.tr.grid_cache,
                   stream.studio_batch, stream.visit, stream.visit.projective, cov.measure,
                   cov.lines, faces):
        path = Path(module.__file__)
        need(path.resolve() == path and sha256(path.read_bytes()).hexdigest() ==
             first["source"].get(path.relative_to(cov.ROOT).as_posix()), "changed_matcher")


def headroom(stream, peak):
    # Stay below the cap. A short fluctuation in unrelated allocations
    # does not justify replaying already inspected camera data.
    import time
    need(peak < 215., "postpone_low_ram")
    end = time.monotonic() + 8.
    available = stream.memory()
    while 2.25 < available <= 2.5 and time.monotonic() < end:
        time.sleep(.25)
        available = stream.memory()
    need(available > 2.5, "postpone_low_ram")


def replay():
    """One serial E97 pass. Retain only 80x80 matcher chips until linking."""
    import psutil
    sys.path.insert(0, str(HERE.parent / "registration"))
    import observations as stream

    def room():
        mem = psutil.Process().memory_info()
        peak = getattr(mem, "peak_wset", mem.rss) / 1048576
        headroom(stream, peak)
        return round(peak, 2)

    room()
    views, expected = cov.read()
    first = cov._sealed(*cov.FIRST)
    _guard(stream, first)
    plan, maps, cam = stream.tr.setup()
    need(cam == first["camera"] and plan.digest == cov._sealed(*cov.VGA)["grid_digest"],
         "wrong_e97_grid")
    keys, prints = [], []
    for key, frames, camera in stream.samples():
        room()
        need(stream.ungraded() and key in first["rows"] and key not in keys and camera == cam
             and not maps.flags.writeable and np.array_equal(plan.plan, maps.ravel())
             and all(plan.check(f.tobytes()) == 0 for f in frames), "unverified_inputs")
        row = first["rows"][key]
        # A failed registration.visit.observe had no appearance descriptor
        # even if the standalone shape succeeded. Preserve its original slot.
        eligible = row["decision"]["scale"] != "no_independent_fit"
        need(not eligible or key in views, "missing_sealed_geometry")
        prints.append(_prints(frames, row["refine"], cam) if eligible else None)
        keys.append(key)
        del frames
    need(len(keys) == 27 and set(keys) == set(first["rows"]), "changed_roll")
    room()
    links = faces.links(prints)
    del prints
    _bind(keys, links, expected)
    _guard(stream, first)
    result = select(views, keys, links)
    result.report.update(development_only=True, blind=False, board=False, checked_exposures=216,
                         direct_graph_reproduced=True, signed_mapping_stored=False,
                         operator_confirmed=False, peak_mib=room())
    return result


if __name__ == "__main__":
    print(json.dumps(replay().report, indent=2, allow_nan=False))
