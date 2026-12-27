"""Challenge repeated material by explicitly looking for competing phases."""
from itertools import combinations

import cv2
import numpy as np

from .borders import projection


def rectify(image, quad, w, h):
    dst = np.array([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]], "f")
    matrix = cv2.getPerspectiveTransform(dst, quad.astype("f"))
    pic = cv2.warpPerspective(image, matrix, (w, h),
                              flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    # Exclude all outer edges. A plain face with a rectangular frame must
    # not be mistaken for a uniquely placed mark.
    u, v = max(5, w//10), max(5, h//10)
    crop = pic[v:h-v, u:w-u].astype(np.float32)
    smoothed = cv2.GaussianBlur(crop, (0, 0), .7)
    return smoothed-cv2.GaussianBlur(smoothed, (0, 0), 3.)


def peaks(image, other):
    h, w = image.shape
    dx, dy = w//4, h//4
    patch = image[dy:h-dy, dx:w-dx]
    if np.std(patch) < 3.:
        return None
    corr = cv2.matchTemplate(other, patch, cv2.TM_CCOEFF_NORMED)
    (_, score, _, (x, y)) = cv2.minMaxLoc(corr)
    y0, x0 = np.ogrid[:corr.shape[0], :corr.shape[1]]
    second = np.max(corr[(y0-y)**2+(x0-x)**2 >= 4**2])
    return score, second, np.hypot(x-dx, y-dy)


def phase(a, b):
    for image in (a, b):
        same = peaks(image, image)
        if not same:
            return "weak"
        if same[1] >= .85:
            return "repeat"
    for source, other in ((a, b), (b, a)):
        score, second, shift = peaks(source, other)
        if score < .70 or shift > max(2., .04*min(a.shape)):
            return "unlinked"
        if score-second < .10:
            return "repeat"
    return "unique"


def test(views, cam, eyes, i, j, axis):
    a, b = views[i].pose, views[j].pose
    if a.axes[axis]@b.axes[axis] < .08:
        return "orientation"
    quads = np.stack([projection(p.xyz()[p.panel(axis)], cam) for p in (a, b)])
    # Measure the optical height of both parallelogram axes, so a nearly
    # edge-on plane cannot be enlarged into an apparently detailed chart.
    area = np.array([abs(cv2.contourArea(q.astype("f"))) for q in quads.reshape(4, 4, 2)])
    edges = np.linalg.norm(np.roll(quads, -1, axis=2)-quads, axis=3).reshape(4, 4)
    w = int(min(224, min(area/np.maximum(1., edges[:, 1::2].max(1)))))
    h = int(min(224, min(area/np.maximum(1., edges[:, ::2].max(1)))))
    if min(w, h) < 40:
        return "oblique"
    states = []
    for e in (0, 1):
        left = rectify(eyes[i][e], quads[0, e], w, h)
        right = rectify(eyes[j][e], quads[1, e], w, h)
        states.append(phase(left, right))
    for reason in ("repeat", "weak", "unlinked"):
        if reason in states:
            return reason
    return "unique"


def links(views, cam, eyes):
    contacts = []
    for axis in (0, 1):
        for i, j in combinations(sorted(views), 2):
            state = test(views, cam, eyes, i, j, axis)
            contacts.append((i, j, axis, state))
    used = {(i, j, k) for i, j, k, state in contacts if state == "unique"}
    complete = len({k for i, j, k in used}) == 2 and len({(i, j) for i, j, k in used}) >= 2
    return contacts, complete
