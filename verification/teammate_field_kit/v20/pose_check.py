"""Advisory OSV8 checks, using one grayscale stereo pair per stop (e.g. mean8).

No calibration, range, planned angle, identity, paths or measurements enter
this module.  A clean result means only that these checks found no problem.
In particular, two different views do not prove a rigid turn or the same box.
"""
import cv2
import numpy as np


_RETAKE = {"camera_moved", "no_change", "one_eye_only", "cut_off", "repeat_pose"}
_STATES = ("ok", "review", "retake")


def _validate(empty, stops):
    if not isinstance(stops, (list, tuple)) or not 1 <= len(stops) <= 3:
        raise ValueError("one_to_three_stops_required")
    shape = None
    for pair in (empty, *stops):
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError("two_eyes_required")
        for image in pair:
            if (not isinstance(image, np.ndarray) or image.ndim != 2
                    or image.dtype != np.uint8 or min(image.shape) < 64
                    or (shape is not None and shape != image.shape)):
                raise ValueError("matching_grayscale_uint8_required")
            shape = image.shape


def _anchors(blank):
    return cv2.goodFeaturesToTrack(blank, 400, .015, 9, blockSize=5)


def _alignment(blank, image, pts):
    """Only accept distributed background tracks, checked in both directions."""
    if pts is None or len(pts) < 24:
        return None
    opts = dict(winSize=(17, 17), maxLevel=2,
                criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 18, .02))
    new, ok, _ = cv2.calcOpticalFlowPyrLK(blank, image, pts, None, **opts)
    back, returned, _ = cv2.calcOpticalFlowPyrLK(image, blank, new, None, **opts)
    keep = ((ok & returned).ravel() != 0) & (np.linalg.norm(back-pts, axis=2).ravel() < .8)
    a, b = pts[keep, 0], new[keep, 0]
    if len(a) < 24:
        return None
    matrix, _ = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC,
                                           ransacReprojThreshold=1.25, maxIters=200)
    if matrix is None or not np.isfinite(matrix).all():
        return None
    h, w = blank.shape
    inliers = np.linalg.norm(a @ matrix[:, :2].T + matrix[:, 2] - b, axis=1) < 1.25
    ref = a[inliers]
    if (len(ref) < max(24, .6*len(a)) or min(np.ptp(ref, axis=0)/[w, h]) < .5
            or len(np.unique(np.floor(4*ref/[w, h]), axis=0)) < 6):
        return None
    corners = np.array([[0., 0.], [0., h-1.], [w-1., 0.], [w-1., h-1.]])
    shift = corners @ matrix[:, :2].T + matrix[:, 2] - corners
    return matrix, shift, b[inliers]


def _difference(blank, image, alignment):
    """Align the empty image only. Learn light changes on matched background."""
    matrix, _, anchors = alignment
    before = cv2.warpAffine(blank, matrix, blank.shape[::-1], borderMode=cv2.BORDER_REPLICATE)
    a = cv2.GaussianBlur(before, (5, 5), 1.).astype(np.float32)
    b = cv2.GaussianBlur(image, (5, 5), 1.).astype(np.float32)
    x, y = np.rint(anchors).astype(int).T
    h, w = blank.shape
    x, y = x.clip(0, w-1), y.clip(0, h-1)
    source, target = a[y, x], b[y, x]
    gain = 1.
    offset = float(np.median(target-source))
    for _ in range(3):
        residual = np.abs(target - gain*source - offset)
        keep = residual <= max(4., 4.5*float(np.median(residual)))
        if np.count_nonzero(keep) < 16:
            return None
        s, t = source[keep], target[keep]
        if np.std(s) > 12.:
            u = s-s.mean()
            gain = float((u @ (t-t.mean())) / (u @ u))
        offset = float(np.median(t-gain*s))
    noise = 1.4826*float(np.median(np.abs(target-gain*source-offset)))
    if not (.65 <= gain <= 1.55 and abs(offset) <= 40. and noise <= 8.):
        return None
    changed = (np.abs(b-gain*a-offset) > max(10., 4.*noise)).astype(np.uint8)
    # Average out isolated pixels, then connect letters on the same face.
    density = cv2.boxFilter(changed, cv2.CV_32F, (5, 5))
    mask = (density >= .32).astype(np.uint8)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))


def _candidate(mask, image):
    """Return a temporary crop for duplicate checks and local warning codes."""
    h, w = mask.shape
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    order = 1 + np.argsort(stats[1:, cv2.CC_STAT_AREA])[::-1]
    if count == 1 or stats[order[0], 4] < max(48, .0007*w*h):
        return None, ["weak_object"] if mask.mean() > .002 else []
    x, y, dx, dy, area = (int(v) for v in stats[order[0]])
    warnings = []
    if area > .65*w*h or (count > 2 and stats[order[1], 4] > .25*area):
        warnings.append("mixed_changes")
    if min(x, y, w-x-dx, h-y-dy) <= 3:
        warnings.append("cut_off")
    crop = image[y:y+dy, x:x+dx]
    obj = (labels[y:y+dy, x:x+dx] == order[0]).astype(np.uint8)
    interior = cv2.erode(obj, np.ones((5, 5), np.uint8), borderType=cv2.BORDER_CONSTANT,
                         borderValue=0)
    features = cv2.goodFeaturesToTrack(crop, 48, .025, 4, mask=interior)
    detail = crop[interior != 0]
    if (min(dx, dy) < 22 or area < .002*w*h or area < .20*dx*dy
            or features is None or len(features) < 6 or not detail.size or np.std(detail) < 5.):
        warnings.append("weak_object")
    return ((x+dx*.5, y+dy*.5), (dx, dy), crop), warnings


def _inspect(reference, anchors, pair):
    for blank, image in zip(reference, pair):
        # A gross light jump can invalidate brightness-constant optical flow.
        # Check the four margins first, leaving a box at the centre out of it.
        def margins(a):
            return (a[:12], a[-12:], a[:, :12], a[:, -12:])

        shifts = [float(np.median(b))-float(np.median(a))
                  for a, b in zip(margins(blank), margins(image))]
        if sum(v > 40. for v in shifts) >= 3 or sum(v < -40. for v in shifts) >= 3:
            return None, ["light_changed"]
    aligned = [_alignment(*args) for args in zip(reference, pair, anchors)]
    if any(a is None for a in aligned):
        return None, ["weak_background"]
    if any(np.linalg.norm(a[1], axis=1).max() > 4. for a in aligned):
        return None, ["camera_moved"]
    if np.linalg.norm(aligned[0][1]-aligned[1][1], axis=1).max() > 1.5:
        return None, ["eyes_disagree"]
    candidates, reasons = [], []
    for blank, image, data in zip(reference, pair, aligned):
        mask = _difference(blank, image, data)
        if mask is None:
            return None, ["light_changed"]
        obj, issues = _candidate(mask, image)
        candidates.append(obj)
        reasons.extend(issues)
    present = sum(obj is not None for obj in candidates)
    if present != 2:
        if not reasons or present:
            reasons.append("one_eye_only" if present else "no_change")
        return None, reasons
    (left, ls, _), (right, rs, _) = candidates
    h, w = reference[0].shape
    if (abs(left[1]-right[1]) > .05*h + .1*max(ls[1], rs[1])
            or abs(left[0]-right[0]) > .25*w
            or any(min(a, b) < .6*max(a, b) for a, b in zip(ls, rs))):
        reasons.append("eyes_disagree")
    return candidates, reasons


def _similarity(first, second):
    """Compare interior print after translation. Equal bounds alone prove little."""
    _, sizes, a = first
    _, other, b = second
    if any(abs(x-y) > max(4, .08*max(x, y)) for x, y in zip(sizes, other)):
        return 0.
    dx, dy = (max(3, int(.15*k)) for k in sizes)
    patch = a[dy:-dy, dx:-dx]
    if (min(patch.shape) < 8 or any(i > j for i, j in zip(patch.shape, b.shape))
            or np.std(patch) < 5.):
        return 0.
    return float(cv2.matchTemplate(b, patch, cv2.TM_CCOEFF_NORMED).max())


def prefix(empty, stops):
    """Check one to three stops, always comparing a stop to earlier ones only."""
    _validate(empty, stops)
    anchors = [_anchors(im) for im in empty]
    prior, reports = [], []
    for index, pair in enumerate(stops, 1):
        current, reasons = _inspect(empty, anchors, pair)
        repeat_of = None
        if current is not None and not reasons:
            for number, before in prior:
                score = min(_similarity(a, b) for a, b in zip(before, current))
                if score >= .96:
                    reasons = ["repeat_pose"]
                    repeat_of = number
                    break
                if score >= .76 and repeat_of is None:
                    reasons = ["weak_turn"]
                    repeat_of = number
            prior.append((index, current))
        reasons = list(dict.fromkeys(reasons))
        state = "retake" if _RETAKE.intersection(reasons) else "review" if reasons else "ok"
        reports.append(dict(state=state, reasons=reasons, repeat_of=repeat_of))
    return dict(state=max((s["state"] for s in reports), key=_STATES.index), stops=reports)


def compare(empty, stops):
    """Check a complete set. Only JSON-safe statuses leave this call."""
    if not isinstance(stops, (list, tuple)) or len(stops) != 3:
        raise ValueError("three_stops_required")
    return prefix(empty, stops)
