"""Geometry-only bounds for a cross-pose contour/crease experiment.

first01 stores direct matching pairs, not their signed vertex permutations
or the winning panel. Enumerate all panel/turn explanations consistent with
the geometry. An upper bound cannot certify an association or an object.
Only two pinned, ungraded numerical predictions are read. Nothing is saved.
"""
from collections import Counter
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "software" / "host_pc"))
from geometry_v11 import measure
from geometry_v11.joint import lines
from geometry_v11.panels import need
from geometry_v11.v20.registration import faces


FIRST = ("v20/registration/first01/predictions.json",
         "32edc8ec8cd0386f795af6096f7471ecf3adb0039b61836c448b430a5dae808f")
VGA = ("v19/duel_action_pred_20261227_131551_242631.json",
       "8a96891c275d9aa1122640d0aca78935995a2137bf6cc3cca59d688746e8ebbf")
STRIP = 5.  # +/-4 pixels for a boundary probe plus one interpolation pixel


def _sealed(name, digest):
    path = ROOT / ".sim_out" / name
    stamp = path.with_suffix(".sha256")
    need(path.resolve() == path and stamp.resolve() == stamp, "aliased_prediction")
    payload = path.read_bytes()
    need(sha256(payload).hexdigest() == digest == stamp.read_text("ascii").strip(),
         "wrong_prediction")
    return json.loads(payload)


def read():
    first, vga = _sealed(*FIRST), _sealed(*VGA)
    need(first["kind"] == "v20_photometric_registration" and first["fit"]["publishable"] is False
         and first["checked_exposures"] == 216 and first["operator_confirmed"] is False
         and vga["type"] == "duel_e97_v1" and vga["route"] == "action"
         and all(p["development_only"] is True and
                 p["blind"] is p["board"] is p["accuracy_verified"] is False for p in (first, vga)),
         "not_ungraded_development")
    cam = first["camera"]
    need(cam == vga["camera"] and set(cam) == set(measure.PARAMS) and len(vga["grid_digest"]) == 64
         and set(first["rows"]) == set(vga["rows"]) and len(first["rows"]) == 27,
         "different_camera_or_roll")
    views = {}
    for key, row in first["rows"].items():
        model = row["refine"]
        if "dims" in model:
            rebuilt = measure.geometry(model["dims"], model["corners"], cam, model["xyz"])
            need(model["accuracy_verified"] is False
                 and all(np.allclose(model[k], v) for k, v in rebuilt.items()), "wrong_geometry")
            views[key] = view(np.asarray(model["corners"], float), cam)
    links = first["fit"]["candidate_edges"]
    need(len(views) == 19 and len(links) == first["fit"]["pairs"], "wrong_roster")
    return views, links


def view(points, cam):
    axes, size = lines.basis(points)
    observers = np.array([[0., 0., 0.], [cam["baseline_mm"], 0., 0.]])
    planes = {frozenset(index): (index, roof)
              for index, roof, _ in faces.panels(points, cam)}
    return SimpleNamespace(uv=lines.projection(points, cam), size=size,
                           side=(observers - points[0]) @ axes.T, planes=planes)


def possibilities(first, second):
    """Same panel eligibility and turn choices as faces.pair_faces, before texture."""
    options = {}
    for a, roof in first.planes.values():
        for b, other in second.planes.values():
            if roof != other:
                continue
            for k in range(4 if roof else 1):
                _, mapping = faces.permutation(SimpleNamespace(first=a, second=b[k:] + b[:k]))
                options.setdefault(mapping, set()).add(frozenset(a))
    return options


def _inside(quad, locations):
    # Convex hull contains the entire probe strip if it contains its ends.
    edge = np.roll(quad, -1, axis=0) - quad
    d = locations[:, None] - quad
    cross = edge[:, 0] * d[..., 1] - edge[:, 1] * d[..., 0]
    return bool((cross >= -1.e-7).all() or (cross <= 1.e-7).all())


def role(v, face, a, b, strip=STRIP):
    """Check each eye separately. A monocular side is not a stable silhouette."""
    normal_bit = 7 ^ (face[0] ^ face[2])
    other_bit = 7 ^ normal_bit ^ (a ^ b)
    axis = other_bit.bit_length() - 1
    distance = v.side[:, axis] - v.size[axis] if a & other_bit else -v.side[:, axis]
    if np.all(distance > 1.e-7):
        kind = "fold"
    elif np.all(distance < -1.e-7):
        kind = "outline"
    else:
        return "mixed", False
    for uv in v.uv:
        start, step = uv[a], uv[b] - uv[a]
        length = np.linalg.norm(step)
        if length < 16.:
            return kind, False
        normal = step[::-1] * [-1., 1.] / length
        panel = uv[list(face)]
        normal *= np.sign(normal @ (panel.mean(0) - start))
        band = start + np.array([[.2], [.8]]) * step
        inner, outer = band + strip * normal, band - strip * normal
        samples = np.vstack((inner, outer))
        if (np.any(samples <= 1.) or np.any(samples >= [638., 478.])
                or not _inside(panel, inner)):
            return kind, False
        if kind == "fold":
            adjacent = uv[[a, b, b ^ normal_bit, a ^ normal_bit]]
            if not _inside(adjacent, outer):
                return kind, False
    return kind, True


def switches(views, face, maps):
    """Return aligned edge identities and the axes with two usable boundaries."""
    switched, resolved, observable = set(), set(), set()
    for i in range(4):
        a, b = face[i], face[(i + 1) % 4]
        edge = tuple((m[a], m[b]) for m in maps)
        evidence = [role(v, tuple(m[j] for j in face), m[a], m[b])
                    for v, m in zip(views, maps, strict=True)]
        kinds = {k for k, _ in evidence}
        if all(ok for _, ok in evidence):
            observable.add(i)
        if kinds == {"fold", "outline"}:
            switched.add(edge)
            if i in observable:
                resolved.add(edge)
    pairs = []
    for i in (0, 1):
        if {i, i + 2} <= observable:
            edges = [tuple((m[face[j]], m[face[(j + 1) % 4]]) for m in maps)
                     for j in (i, i + 2)]
            pairs.append(sum(e in resolved for e in edges))
    return switched, resolved, max(pairs, default=0)


def compatible(views, maps):
    """Use solve.Problem.build's size veto only, never select a correspondence by size."""
    lengths = []
    for v, mapping in zip(views, maps, strict=True):
        order = [(mapping[i] ^ mapping[0]).bit_length() - 1 for i in (1, 2, 4)]
        lengths.append(v.size[order])
    return bool(np.ptp(np.log(lengths), axis=0).max() < np.log(1.18))


def triangle(views, ab, ac, bc):
    """Require all three directed links, including the edge not touching A."""
    count = Counter()
    possible, guaranteed = set(), None
    sets = (ab, ac, bc)
    count["map_triples"] = len(ab) * len(ac) * len(bc)
    for p, q, r in product(*sets):
        if tuple(r[i] for i in p) != q:
            continue
        count["closed_maps"] += 1
        maps = (tuple(range(8)), p, q)
        rigid = compatible(views, maps)
        for a, b, c in product(ab[p], ac[q], bc[r]):
            count["closed_explanations"] += 1
            if a != b or frozenset(p[j] for j in a) != c:
                guaranteed = set()
                continue
            face, roof = views[0].planes[a]
            if roof:
                count["common_roof"] += 1
                guaranteed = set()
                continue
            count["common_wall"] += 1
            raw, resolved, pair = switches(views, face, maps)
            count["switched"] += bool(raw)
            count["resolved"] += bool(resolved)
            count["opposite_supported"] += pair >= 1
            count["both_switched"] += pair == 2
            count["rigid_resolved"] += rigid and bool(resolved)
            count["rigid_opposite_supported"] += rigid and pair >= 1
            count["rigid_both_switched"] += rigid and pair == 2
            possible |= resolved
            guaranteed = resolved if guaranteed is None else guaranteed & resolved
    # A direct edge in the stored graph does not certify cycle consistency.
    if count["map_triples"] != count["closed_maps"]:
        guaranteed = set()
    count["possible_directed_edges"] = len(possible)
    count["forced_directed_edges"] = len(guaranteed or ())
    count["unique_wall_given_closure"] = int(count["closed_explanations"] == count["common_wall"] == 1)
    return count


def analyze(views, links):
    edges = {}
    for pair in links:
        a, b = sorted(pair)
        need(a != b and a in views and b in views and (a, b) not in edges, "invalid_direct_link")
        edges[a, b] = possibilities(views[a], views[b])
        need(edges[a, b], "no_admissible_panel")
    steps = ("triangle", "closed_maps", "common_wall", "unique_wall_given_closure", "switched",
             "resolved", "opposite_supported", "both_switched", "forced_directed_edges",
             "rigid_resolved", "rigid_opposite_supported", "rigid_both_switched")
    totals = Counter()
    coverage = {stage: set() for stage in steps}
    for triple in combinations(sorted(views), 3):
        keys = list(combinations(triple, 2))
        if not all(pair in edges for pair in keys):
            continue
        info = triangle([views[k] for k in triple], *(edges[pair] for pair in keys))
        info["triangle"] = 1
        for stage in steps:
            if info[stage]:
                totals[stage] += 1
                coverage[stage].update(triple)
        totals["possible_edge_triples"] += info["possible_directed_edges"]
    return dict(direct_pairs=len(edges), strip_px=STRIP, texture_verified=False,
                signed_mapping_stored=False, physical_identity=False,
                triangles={k: totals[k] for k in steps}, visits={k: len(coverage[k]) for k in steps},
                possible_edge_triples=totals["possible_edge_triples"],
                next_step="verify_signed_wall_links" if totals["rigid_opposite_supported"] else "stop")


if __name__ == "__main__":
    print(json.dumps(analyze(*read()), indent=2))
