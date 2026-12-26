"""Independent finite-line graphs from each rectified eye.

The sole nomination is a coarse rectangle. No edge, projected direction,
corner position, object category or size is supplied to a line detector.
"""
from dataclasses import dataclass
from itertools import combinations, product

import cv2
import numpy as np

from geometry_v11.panels import need

EPS = 1.e-9
EXT = 6.  # maximal endpoint continuation, half a native support aperture
PAIRS = np.array([[0,1], [2,3], [4,5], [0,2], [1,3], [0,4], [1,5]])
FAMILY = np.array([0, 0, 0, 1, 1, 2, 2])


def cross(a, b):
    return a[..., 0]*b[..., 1]-a[..., 1]*b[..., 0]


@dataclass
class Stroke:
    ends: np.ndarray
    line: np.ndarray
    covariance: np.ndarray
    strength: float
    length: float

    def residual(self, point):
        return point@self.line[:2]+self.line[2]

    def sigma(self, point):
        t = (point-self.ends[0])@(self.ends[1]-self.ends[0])/self.length**2
        l = np.stack([np.ones_like(t), t-.5], -1)
        return np.sqrt(np.sum((l@self.covariance)*l, -1))


def refine(ends, gradients):
    """Follow one polarity, estimate intercept and slope from signed edge peaks."""
    direction = ends[1]-ends[0]
    length = np.linalg.norm(direction)
    if length < 8.:
        return None
    t = direction/length
    n = t[[1, 0]]*[-1., 1.]
    v = np.linspace(.5/length, 1.-.5/length, int(length))
    p = ends[0]+v[:, None]*direction
    offsets = np.arange(-4., 4.1, .5)
    xy = p[:, None]+offsets[:, None]*n
    sampled = cv2.remap(gradients, xy.astype("f"), None, cv2.INTER_LINEAR)
    signed = sampled@n
    polarity = np.sign(np.median(signed[:, 6:11]))
    if not polarity:
        return None
    signed *= polarity
    j = np.argmax(signed[:, 3:-3], axis=1)+3
    a, b, c = [signed[np.arange(len(j)), j+k] for k in (-1, 0, 1)]
    peak = offsets[j]+.25*(c-a)/np.maximum(EPS, 2.*b-a-c)
    keep = (b >= 3.) & (abs(peak) <= 2.) & (c <= b) & (a <= b)
    if keep.sum() < 6 or keep.mean() < .55 or np.ptp(v[keep]) < .65:
        return None
    design = np.column_stack([np.ones(len(v)), v-.5])
    weights = (b/np.hypot(8., b))*keep
    w = weights
    for _ in range(4):
        a = design.T*w
        gram = a@design
        beta = np.linalg.solve(gram, a@peak)
        residual = peak-design@beta
        w = weights/np.hypot(1., residual/.5)
    mad = float(1.4826*np.median(abs(residual[keep])))
    if mad > 1. or max(abs(beta[0]-.5*beta[1]), abs(beta[0]+.5*beta[1])) > 2.:
        return None
    # Correlated gradients span adjacent pixels. Add a shared localization
    # floor and preserve the extrapolation leverage of short, broken lines.
    covariance = (mad**2+1./12.)*3.*np.linalg.inv(gram)
    covariance[0, 0] += 1./48.
    ends = ends+(beta[0]+np.array([-.5, .5])*beta[1])[:, None]*n
    v = ends[1]-ends[0]
    norm = v[[1, 0]]*[-1., 1.]/np.linalg.norm(v)*polarity
    line = np.r_[norm, -norm@ends[0]]
    return Stroke(ends, line, covariance, float(weights.mean()), float(np.linalg.norm(v)))


def detect(image, rect):
    x, y, w, h = rect
    need(image.shape == (480, 640) and image.dtype == np.uint8, "wrong_rectified_image")
    box = np.ascontiguousarray(image[y:y+h, x:x+w])
    result = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(box)[0]
    if result is None:
        return []
    source = result.reshape(-1, 2, 2).astype(float)+[x, y]
    order = np.argsort(-np.linalg.norm(source[:, 0]-source[:, 1], axis=1))[:160]
    g = np.stack([cv2.Sobel(image, cv2.CV_32F, i, 1-i, scale=.125) for i in (1, 0)], -1)
    edges = []
    for k in order:
        edge = refine(source[k], g)
        if edge is None or contained(edge, edges):
            continue
        edge = extend(edge, g, rect)
        if not contained(edge, edges):
            edges.append(edge)
    result = []
    for edge in sorted(edges, key=lambda e:-e.length*e.strength):
        if not contained(edge, result):
            result.append(edge)
    return result


def contained(edge, accepted):
    """Never count a collinear fragment of an already traced physical span."""
    if not accepted:
        return False
    mid = edge.ends.mean(0)
    axes = np.stack([a.line for a in accepted])
    center = np.stack([a.ends.mean(0) for a in accepted])
    size = np.asarray([a.length for a in accepted])
    same = (axes[:, :2]@edge.line[:2] > 0.) & (size >= .8*edge.length)
    near = abs(axes[:, :2]@edge.ends.T+axes[:, 2:]).max(1) < 1.25
    return bool(np.any(same & near & (np.linalg.norm(center-mid, axis=1) <= .5*size)))


def extend(edge, gradient, rect):
    """Bridge fragmented chains only along signed supporting gradients.

    No graph relation supplies a missing line. Trace both ways from a
    detected segment until a full PSF neighborhood contains no evidence.
    """
    x, y, w, h = rect
    radius = int(np.hypot(w, h))
    for _ in range(3):
        t = (edge.ends[1]-edge.ends[0])/edge.length
        n = edge.line[:2]
        domain = np.arange(-radius, radius+1)
        mid = edge.ends.mean(0)
        center = mid+domain[:, None]*t
        valid = np.all((center >= [x+2, y+2]) & (center < [x+w-2, y+h-2]), axis=1)
        offsets = np.arange(-2., 2.01, .5)
        xy = center[:, None]+offsets[:, None]*n
        field = cv2.remap(gradient, xy.astype("f"), None, cv2.INTER_LINEAR)
        strength = field@n
        peak = np.argmax(strength, axis=1)
        top = strength[np.arange(len(peak)), peak]
        radial = field[np.arange(len(peak)), peak]@t
        hit = valid & (top >= 3.) & (abs(radial) <= top) & (abs(offsets[peak]) < 2.)
        support = domain[hit]
        pieces = np.split(support, np.flatnonzero(np.diff(support) > EXT)+1)
        start, stop = -.5*edge.length, .5*edge.length
        for run in pieces:
            if len(run) and run[0] <= stop and run[-1] >= start:
                start = min(start, run[0])
                stop = max(stop, run[-1])
        if stop-start < edge.length+1.:
            break
        traced = refine(mid+np.asarray([start, stop])[:, None]*t, gradient)
        if traced is None or traced.line[:2]@n <= 0.:
            break
        edge = traced
    return edge


def links(edges):
    """Join either two ends (L) or one end on a continuing line (T).

    Interior-to-interior crossings are not junctions. One adjoining line
    may continue through a corner under occlusion or a collinear background.
    """
    joined = {(i, j):{} for i in range(len(edges)) for j in (0, 1)}
    if not edges:
        return joined
    eq = np.stack([a.line for a in edges])
    cuts = np.cross(eq[:, None], eq[None])
    i, j = np.where(np.triu(abs(cuts[:, :, 2]) >= .25, 1))
    z = cuts[i, j, :2]/cuts[i, j, 2:]
    ids = np.column_stack([i, j])
    ends = np.stack([a.ends for a in edges])[ids]
    t = ends[:, :, 1]-ends[:, :, 0]
    length = np.linalg.norm(t, axis=-1)
    along = np.sum((z[:, None]-ends[:, :, 0])*t, axis=-1)/length
    which = (along > .5*length).astype(int)
    nearest = np.minimum(along, length-along)
    pad = np.minimum(EXT, .5*length)
    ok = (nearest >= -pad).all(1) & (abs(nearest) <= pad).any(1)
    for a, b, p, (ia, ib) in zip(i[ok], j[ok], z[ok], which[ok], strict=True):
        u, v = (int(a), int(ia)), (int(b), int(ib))
        joined[u][v] = joined[v][u] = p
    return joined


@dataclass
class Wall:
    crossbars: tuple
    opposite: int
    near: np.ndarray
    far: np.ndarray
    side: float


def walls(shared, edges, graph):
    """Find all closed four-cycles incident to a candidate shared crease."""
    bar = edges[shared]
    first = graph[shared, 0]
    second = graph[shared, 1]
    for (a, ia), (b, ib) in product(first, second):
        if a == b:
            continue
        c = graph[a, 1-ia]
        d = graph[b, 1-ib]
        for (k, end), x in c.items():
            if k in (a, b, shared) or (k, 1-end) not in d:
                continue
            y = d[k, 1-end]
            near = np.stack([first[a, ia], second[b, ib]])
            far = np.stack([x, y])
            path = np.vstack([near, far[::-1]])
            diff = np.roll(path, -1, axis=0)-path
            turn = cross(diff, np.roll(diff, -1, axis=0))
            if np.linalg.norm(diff, axis=1).min() < 5. or turn.min()*turn.max() <= 0.:
                continue
            side = bar.residual(far)
            if side[0]*side[1] <= 0.:
                continue
            yield Wall((a, b), k, near, far, float(side.mean()))


def obscured(shared, edges, graph):
    """One terminating crossbar hidden in this eye. Never synthesize that edge.

    The opposite post itself must be traced. Its measured free endpoint
    remains uncertain along the post until independently confirmed.
    """
    bar = edges[shared]
    for tip in (0, 1):
        for (rail, tip1), v in graph[shared, tip].items():
            for (other, tip2), q in graph[rail, 1-tip1].items():
                if other in (shared, rail):
                    continue
                post = edges[other]
                near = bar.ends.copy()
                far = post.ends[[tip2, 1-tip2]] if tip == 0 else post.ends[[1-tip2, tip2]]
                near[tip] = v
                far[tip] = q
                inward = bar.residual(far)
                if inward.min()*inward.max() <= 0. or abs(inward).min() < EXT:
                    continue
                path = np.vstack([near, far[::-1]])
                delta = np.roll(path, -1, axis=0)-path
                bends = cross(delta, np.roll(delta, -1, axis=0))
                if bends.min()*bends.max() <= 0.:
                    continue
                pair = (rail, None) if tip == 0 else (None, rail)
                yield Wall(pair, other, near, far, float(inward.mean()))


@dataclass
class Ladder:
    points: np.ndarray
    cov: np.ndarray
    lines: list
    ids: tuple
    gain: float

    def reorder(self, flip, swap):
        points = np.arange(6).reshape(3, 2)
        bars = np.arange(3)
        if swap:
            bars = np.array([0, 2, 1])
        points = points[bars]
        if flip:
            points = points[:, ::-1]
        order = np.r_[bars, 1+points[1:].ravel()]
        return Ladder(self.points[points.ravel()], self.cov[points.ravel()],
                      [self.lines[i] for i in order], tuple(self.ids[i] for i in order), self.gain)


def vertices(strokes, coarse):
    """Shared endpoints are checked using all incident edge observations."""
    points, cov = [], []
    for index, guess in enumerate(coarse):
        rows = [strokes[k] for k in np.flatnonzero((PAIRS == index).any(1)) if strokes[k] is not None]
        if len(rows) == 1:
            post, = rows
            p = post.ends[np.argmin(np.linalg.norm(post.ends-guess, axis=1))]
            n = post.line[:2]
            u = n[[1, 0]]*[-1., 1.]
            points.append(p)
            cov.append(post.sigma(p)**2*np.outer(n, n)+EXT**2*np.outer(u, u))
            continue
        mat = np.stack([a.line for a in rows])
        sigma = np.array([a.sigma(guess) for a in rows])
        w = mat[:, :2].T/sigma**2
        inv = np.linalg.inv(w@mat[:, :2])
        p = -inv@w@mat[:, 2]
        if np.max(abs(mat[:, :2]@p+mat[:, 2])/sigma) > 3.:
            return None
        points.append(p)
        cov.append(inv)
    return np.stack(points), np.stack(cov)


def ladders(edges, *, partial=True):
    graph = links(edges)
    results = []
    for k in range(len(edges)):
        complete = list(walls(k, edges, graph))
        if not complete:
            continue
        both = list(combinations(complete, 2))
        full = {tuple(sorted([a.opposite, b.opposite])) for a, b in both}
        if partial:
            for a, b in product(complete, obscured(k, edges, graph)):
                if tuple(sorted([a.opposite, b.opposite])) not in full:
                    both.append((a, b))
        for a, b in both:
            if a.side*b.side >= 0.:
                continue
            ids = (k, a.opposite, b.opposite, *a.crossbars, *b.crossbars)
            if len(set(ids)) != 7:
                continue
            strokes = [edges[i] if i is not None else None for i in ids]
            guess = np.vstack([a.near, a.far, b.far])
            accepted = vertices(strokes, guess)
            if accepted is None:
                continue
            point, cov = accepted
            # Never keep a six-vertex graph of nearly unresolved crossings.
            spread = np.sqrt(np.trace(cov, axis1=1, axis2=2))
            if spread.max() > np.hypot(EXT, 1.):
                continue
            gain = sum(a.strength*a.length for a in strokes if a is not None)
            results.append(Ladder(point, cov, strokes, ids, gain))
    return sorted(results, key=lambda r:-r.gain)


def pairs(left, right):
    for a, raw in product(left, right):
        for flip, swap in product((False, True), repeat=2):
            b = raw.reorder(flip, swap)
            if any(i is None and j is None for i, j in zip(a.lines, b.lines, strict=True)):
                continue
            difference = a.points-b.points
            error = np.sqrt(np.diagonal(a.cov+b.cov, axis1=1, axis2=2))
            if np.any(abs(difference[:, 1]) > 3.*error[:, 1]):
                continue
            if not np.all((difference[:, 0] > -3.*error[:, 0]) &
                          (difference[:, 0] < 96.+3.*error[:, 0])):
                continue
            yield a, b
