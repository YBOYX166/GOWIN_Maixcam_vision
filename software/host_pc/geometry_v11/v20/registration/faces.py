"""Reciprocal print registration without a label, nominal size, or archive name.

Views are *independent* stereo fits. The first four left exposures nominate
a transform; last four right exposures can only veto it. A print can repeat
on other products, so even a perfect match does not establish identity.
"""
from dataclasses import dataclass
from itertools import combinations

import cv2
import numpy as np

from ...joint import lines
from ...panels import need


class Local:
    """Unserializable, short-lived optical evidence."""
    __slots__ = ()

    def __reduce__(self):
        raise TypeError("local_observations_only")


@dataclass(frozen=True, repr=False)
class Face(Local):
    index: tuple
    roof: bool
    left: np.ndarray
    right: np.ndarray


@dataclass(frozen=True, repr=False)
class Match(Local):
    first: tuple
    second: tuple
    quality: float
    tiles: int


@dataclass(frozen=True, repr=False)
class Link(Local):
    i: int
    j: int
    patches: tuple
    order: tuple       # second-pose axis index for each first-pose axis
    mapping: tuple     # signed permutation as eight vertex correspondences


SIZE = 80
CANON = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]]) * (SIZE-1)


def panels(points, cam):
    """Visible, well-resolved planes common to the two optical centres."""
    uv = lines.projection(points, cam)
    for high, axis in np.argwhere(lines.facing(points, cam)):
        bit = int(lines.BITS[axis])
        if not axis:
            if not high:
                continue
            corners = np.array([1, 3, 7, 5])
        else:
            span = 6 ^ bit
            corners = int(high)*bit + np.array([1, 1+span, span, 0])
        if cv2.contourArea(np.float32(uv[0, corners]), oriented=True) < 0:
            corners = corners[[0, 3, 2, 1] if not axis else [1, 0, 3, 2]]
        q = uv[:, corners]
        area = min(cv2.contourArea(np.float32(x), oriented=True) for x in q)
        lengths = np.linalg.norm(q - np.roll(q, 1, axis=1), axis=2)
        # The minimum altitude protects strongly oblique slivers.
        if area >= 800. and lengths.min() >= 16. and area/lengths.max() >= 14.:
            yield tuple(map(int, corners)), bool(axis == 0), q


def _band(image, vertices):
    h = cv2.getPerspectiveTransform(np.float32(vertices), CANON)
    field = cv2.warpPerspective(image, h, (SIZE, SIZE), flags=cv2.INTER_LINEAR)
    band = cv2.GaussianBlur(field, (0, 0), .95) - cv2.GaussianBlur(field, (0, 0), 4.)
    return band / np.sqrt(cv2.GaussianBlur(band*band, (0, 0), 4.) + 16.)


def extract(training_left, challenge_right, points, cam):
    result = []
    for ids, roof, uv in panels(points, cam):
        a, b = _band(training_left, uv[0]), _band(challenge_right, uv[1])
        if min(p[10:-10, 10:-10].std() for p in (a, b)) >= .28:
            result.append(Face(ids, roof, a, b))
    return tuple(result)


def _cc(a, b):
    x, y = a.ravel(), b.ravel()
    x = x - x.mean()
    y = y - y.mean()
    return float((x @ y) / np.sqrt(max(1.e-8, float(x @ x) * float(y @ y))))


def shift(a, b):
    margin = 12
    region = a[margin:-margin, margin:-margin]
    # Search only for the displacement remaining after independent geometry.
    scores = cv2.matchTemplate(b[5:-5, 5:-5], region, cv2.TM_CCOEFF_NORMED)
    y, x = np.unravel_index(np.argmax(scores), scores.shape)
    if scores[y, x] < .52 or not (0 < min(x, y) and max(x, y) < 14):
        return None
    row, col = np.ogrid[:15, :15]
    outside = (row-y)**2 + (col-x)**2 >= 16
    if scores[outside].max() > scores[y, x] - .05:
        return None
    def sub(axis):
        v, u, w = axis
        return float(np.clip((w-v) * .5 / max(.0001, 2.*u-w-v), -.5, .5))
    return np.array([x-7+sub(scores[y, x-1:x+2]), y-7+sub(scores[y-1:y+2, x])])


def proof(a, b, offset):
    patch = cv2.getRectSubPix(b, (60, 60), tuple(offset + (SIZE-1)*.5))
    ref = a[10:-10, 10:-10]
    score = _cc(ref, patch)
    if score < .55:
        return None
    occupancy = np.zeros((3, 3), bool)
    for j, i in np.ndindex((3, 3)):
        sl = np.s_[j*20:(j+1)*20, i*20:(i+1)*20]
        x, y = ref[sl], patch[sl]
        occupancy[j, i] = min(x.std(), y.std()) >= .23 and _cc(x, y) >= .49
    if (occupancy.sum() < 4 or occupancy.any(0).sum() < 2 or occupancy.any(1).sum() < 2):
        return None
    return score, int(occupancy.sum())


def pair_faces(a, b):
    if a.roof != b.roof:
        return None
    choices = []
    for turn in range(4 if a.roof else 1):
        other = np.ascontiguousarray(np.rot90(b.left, turn))
        step = shift(a.left, other)
        if step is None:
            continue
        back = shift(other, a.left)
        if back is None or np.linalg.norm(step + back) >= .8:
            continue
        primary = proof(a.left, other, step)
        held = proof(a.right, np.ascontiguousarray(np.rot90(b.right, turn)), step)
        if primary is None or held is None:
            continue
        q, count = min(primary[0], held[0]), min(primary[1], held[1])
        choices.append(Match(a.index, b.index[turn:]+b.index[:turn], q, count))
    return choices[0] if len(choices) == 1 else None


def permutation(m):
    """A common oriented face fixes all eight labels, including the hidden four."""
    x, y = np.array(m.first), np.array(m.second)
    ax = 7 ^ int(x[0]^x[2])
    ay = 7 ^ int(y[0]^y[2])
    need(ax in (1, 2, 4) and ay in (1, 2, 4), "face_missing_normal")
    ids = np.empty(8, int)
    ids[x] = y
    ids[x^ax] = y^ay
    order = ids[[1, 2, 4]] ^ ids[0]
    need(order[0] == 1 and set(order) == {1, 2, 4} and not ids[0]&1, "different_vertical")
    return tuple(int(v).bit_length()-1 for v in order), tuple(map(int, ids))


def links(views):
    """All pairs, no transitive closure and no nearest-size grouping."""
    hits = []
    for i, j in combinations(range(len(views)), 2):
        if views[i] is None or views[j] is None:
            continue
        matches = tuple(m for a in views[i].faces for b in views[j].faces
                        if (m := pair_faces(a, b)) is not None)
        if not matches:
            continue
        maps = {permutation(m) for m in matches}
        if len(maps) != 1:
            continue
        order, mapping = next(iter(maps))
        hits.append(Link(i, j, matches, order, mapping))
    return tuple(hits)


def groups(links):
    """Accept only a maximal direct clique with path-independent signed mappings."""
    lookup = {(k.i, k.j): k for k in links}
    graph = {}
    for i, j in lookup:
        graph.setdefault(i, set()).add(j)
        graph.setdefault(j, set()).add(i)

    def visit(chosen, candidates, used):
        if not candidates and not used:
            yield tuple(sorted(chosen))
        for i in sorted(candidates):
            yield from visit(chosen | {i}, candidates & graph[i], used & graph[i])
            candidates.remove(i)
            used.add(i)

    for group in visit(set(), set(graph), set()):
        if not (2 <= len(group) <= 12):
            continue
        transforms = {group[0]: np.arange(8)}
        order = {group[0]: np.arange(3)}
        basis = []
        for i, j in combinations(group, 2):
            link = lookup[i, j]
            ids = np.asarray(link.mapping)[transforms[i]]
            if j in transforms and not np.array_equal(transforms[j], ids):
                break
            transforms[j] = ids
            order[j] = np.asarray(link.order)[order[i]]
            basis.append(link)
        else:
            yield group, tuple(order[i] for i in group), tuple(basis)
