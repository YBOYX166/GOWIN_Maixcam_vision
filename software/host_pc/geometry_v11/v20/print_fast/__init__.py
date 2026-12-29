"""Bounded, per-call association for the three independent print passes.

Use Ground.make in place of constrained.ground.Ground.make, or call
print_net with an existing layout. No fit, evidence or admission state is
shared between calls. The returned Network is the original solver type.
"""
from itertools import combinations

import cv2
import numpy as np

from ...panels import need
from .. import translation
from ..constrained.ground import Ground as _Ground
from ..faceprint import ties
from .matching import aligned, correspond


def _coordinates(points, projection):
    return ties.homogeneous(ties.xy_from(ties.homogeneous(points), projection))


def _group(indices, planes, geometry, eyes, chart, masks, checkpoint):
    """At most three rectified images, all of one physical side and eye."""
    local, unit, up = geometry
    extent, scale = chart
    maps, patches = {}, {}
    for i in indices:
        if checkpoint is not None:
            checkpoint()
        plane = planes[i]
        transform = ties.frame(plane, local[plane.view], unit, up) @ scale
        maps[i] = transform
        pixels = cv2.warpPerspective(eyes[plane.view][plane.eye], transform, extent,
                                     flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        patches[i] = (pixels, plane.slope)
    for a, b in combinations(indices, 2):
        if planes[a].view == planes[b].view:
            continue
        if checkpoint is not None:
            checkpoint()
        pair = correspond(*aligned(patches[a], patches[b]), masks=masks)
        if pair is not None:
            yield ties.Transfer(a, b, _coordinates(pair[0], maps[a]),
                                _coordinates(pair[1], maps[b]))


def collect(floor, p, cam, eyes, *, checkpoint=None):
    """Construct exactly the same directed associations as translation.collect."""
    if checkpoint is not None:
        checkpoint()
    unit = ties.axes(ties.normaliser(floor.layout), p[:9])
    local = floor.local(p)
    planes, groups, charts = [], {}, {}
    for view, pose in enumerate(local):
        for plane in ties.heads(pose, cam, unit):
            if plane.view != view:
                continue
            key = plane.axis, plane.eye, plane.side
            groups.setdefault(key, []).append(len(planes))
            planes.append(plane)
            if plane.axis not in charts:
                charts[plane.axis] = ties.chart(p[:9], plane.axis, cam)
    geometry = local, unit, floor.layout.vertical
    masks, pairs = {}, []
    for (axis, _, _), indices in groups.items():
        pairs.extend(_group(indices, planes, geometry, eyes, charts[axis], masks, checkpoint))
    # Restore the precise lexicographic combinations order of the reference.
    # This fixes both the optimizer's row order and the sealed trace.
    pairs.sort(key=lambda t: (t.source, t.dest))
    if checkpoint is not None:
        checkpoint()
    return translation.Network(floor, planes, pairs)


def print_net(layout, p, cam, eyes, *, checkpoint=None):
    """Preserve the shared-ground to translation coordinate check."""
    state = layout.print_state(p)
    floor = translation.Ground(layout.layout, layout.tangent, layout.above)
    need(np.allclose(floor.vertices(state), layout.vertices(p), atol=1.e-6, rtol=0.),
         "translation_conversion")
    return collect(floor, state, cam, eyes, checkpoint=checkpoint)


class Ground(_Ground):
    """Opt-in layout with the original initialization, fit and coordinate map."""
    def print_net(self, p, cam, eyes, *, checkpoint=None):
        return print_net(self, p, cam, eyes, checkpoint=checkpoint)
