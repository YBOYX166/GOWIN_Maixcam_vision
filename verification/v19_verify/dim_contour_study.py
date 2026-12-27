"""Diagnostic only. No cuboid decision, shape, image, absolute pixel or IO.

The 32 original exposures must pass the original wire, synchronization,
generation and motion checks *before* this call. Only exposures 0:8 may
nominate corners. Two eyes are tested independently, without polarity sharing.

A row-pair difference at exactly the same integer columns removes an additive
column pattern. A slanted step becomes a pulse of known width and orientation.
Projecting every pulse off the constant and linear terms removes row offsets
and ramps before any comparison. This does NOT identify arbitrary fixed
patterns warped by rectification, nor remove a real printed edge. Native Q6
can supply an independent termination test but no hidden dimension.
"""
import zlib

import numpy as np
from udp_contest_v9 import DTYPE


SHAPE = (480, 640)
EYES = ("left", "right")
N_BANDS = 20
OFFSETS = np.arange(-5., 5.01, .25)
HALF_BIN = float((OFFSETS[1]-OFFSETS[0])*.5)


def _need(ok, code):
    if not ok:
        raise ValueError(code)


def _inputs(frames, cam, points):
    _need(len(frames) == 32 and all(type(f) is np.ndarray and f.dtype == DTYPE and
          f.shape == SHAPE and not f.flags.writeable and f.flags.c_contiguous
          for f in frames), "immutable_vga32")
    _need(not any(np.shares_memory(frames[i], frames[j]) for i in range(32)
                  for j in range(i)), "aliased_exposures")
    # Native acquisition has its own anti-replay gate. Never infer that a
    # changed disparity or changing other camera refreshed a frozen exposure.
    for field in ("raw_left", "raw_right"):
        _need(len({zlib.crc32(f[field].tobytes()) for f in frames}) == 32,
              "repeated_eye")
    c = {key: float(cam[key]) for key in ("fx", "fy", "cx", "cy", "d_cx", "baseline_mm")}
    _need(np.isfinite(list(c.values())).all() and
          min(c["fx"], c["fy"], c["baseline_mm"]) > 0., "invalid_camera")
    p = np.asarray(points, float)
    _need(p.shape == (8, 3) and np.isfinite(p).all() and p[:, 2].min() > 0., "invalid_points")
    axes = p[[1, 2, 4]]-p[0]
    sizes = np.linalg.norm(axes, axis=1)
    _need(sizes.min() > 0., "invalid_spans")
    unit = axes/sizes[:, None]
    design = (np.arange(8)[:, None] & [1, 2, 4]) != 0
    _need(np.max(abs(unit@unit.T-np.eye(3))) < 1.e-4 and
          np.max(abs(p[0]+design@axes-p)) < .02, "invalid_cuboid")
    eyes = np.array([[0., 0., 0.], [c["baseline_mm"], 0., 0.]])
    _need(np.all((eyes-p[0])@unit[1:].T < 0.), "not_a_visible_fold")
    view = (p[None, :, :2]-eyes[:, None, :2])/p[None, :, 2:]
    view *= [c["fx"], c["fy"]]
    view += np.array([[c["cx"], c["cy"]], [c["cx"]-c["d_cx"], c["cy"]]])[:, None]
    return p, c, view


def _at(line, rows):
    return (line[:, 0, 0, None]+(rows-line[:, 0, 1, None]) *
            ((line[:, 1, 0]-line[:, 0, 0])/(line[:, 1, 1]-line[:, 0, 1]))[:, None])


def _pairs(view, edge):
    """Use common epipolar heights. Never reuse a sampled integer row."""
    line, fold = view[:, edge:edge+2], view[:, :2]
    rise = line[0, 0, 1]-line[0, 1, 1]
    if rise <= 0. or fold[0, 0, 1] <= fold[0, 1, 1]:
        return None
    low = max(line[0, 1, 1]+.10*rise, fold[0, 1, 1]+1.)
    high = min(line[0, 0, 1]-.10*rise, fold[0, 0, 1]-1.)
    if low < 0. or high > SHAPE[0]-1 or high-low < 2*N_BANDS-1:
        return None
    rows = np.arange(np.ceil(low), np.floor(high)+1, dtype=int)
    xe = _at(line, rows)
    # Long oblique lines are partitioned so the pulse doesn't reach another
    # side of the parcel. A near-vertical line is not rescued by widening it.
    parts = max(1, int(np.ceil(np.max(np.ptp(xe, axis=1))/12.)))
    length = len(rows)//(2*parts)
    if length < 1 or length*parts < N_BANDS:
        return None
    first = (np.arange(parts)[:, None]*(2*length)+np.arange(length)).ravel()
    pair = np.stack([first, first+length])
    bands = np.arange(len(first))*N_BANDS//len(first)
    return rows[pair], xe[:, pair], _at(fold, rows)[:, pair], bands


def _stack(frames, name, rows, cols):
    """Four disjoint temporal blocks. The only samples are actual pixels."""
    a, b = rows
    stack = np.stack([f[name][a[:, None], cols].astype("i2")-f[name][b[:, None], cols]
                      for f in frames])
    blocks = stack.reshape(4, 8, *stack.shape[1:])
    # Changes elsewhere in the image cannot turn a perfectly repeated local
    # fixed pattern into independent temporal evidence for a dim contour.
    signatures = [{zlib.crc32(np.diff(w, n=2, axis=1).tobytes()) for w in block}
                  for block in blocks]
    return blocks.mean(axis=1), min(map(len, signatures)), len(set.union(*signatures))


def _templates(x, line, direction):
    u = direction*(x[None]-line[..., None])
    # Softly blurred step. No optical value is resampled.
    step = .5*np.tanh(u[:, :, None, :]-OFFSETS[None, None, :, None])
    pulse = step[0]-step[1]
    span = np.arange(x.shape[-1], dtype=float)
    span -= span.mean()
    pulse -= pulse.mean(2, keepdims=True)
    pulse -= (np.einsum("rkw,w->rk", pulse, span)/(span@span))[..., None]*span
    return pulse


def _profiles(images, pulse, bands):
    """Equal votes per height block, irrespective of row or temporal count."""
    correlations = np.einsum("trw,rkw->trk", images, pulse)
    power = np.einsum("rkw,rkw->rk", pulse, pulse)
    num = np.stack([correlations[:, bands == i].sum(1) for i in range(N_BANDS)], axis=1)
    den = np.stack([power[bands == i].sum(0) for i in range(N_BANDS)])
    safe = np.maximum(den, 1.e-12)
    return num/np.sqrt(safe), num/safe


def _votes(held):
    # Descriptive cluster evidence. It is not a p-value. Bilinear taps,
    # adjacent silicon rows and temporal ISP processing can be correlated.
    mean = float(held.mean())
    spread = float(held.std(ddof=1)/np.sqrt(len(held)))
    positive = int(np.count_nonzero(held > 0.))
    return dict(dn=mean, block_se_dn=spread, positive=positive,
                supported=bool(positive >= 9 and mean > 3.*spread))


def _rival(images, pulse, bands, k, reference):
    # Fit a second step *after* subtracting the selected pulse in each row.
    # This avoids interpreting high side lobes of one step as a printed bar.
    # Unknown sampling phase and PSF width perturb a single step in its
    # first and second spatial derivative directions. Project those out too.
    # Otherwise even a single high-contrast ramp produces two stable echoes.
    basis, _ = np.linalg.qr(pulse[:, k-1:k+2, :].transpose(0, 2, 1), mode="reduced")
    scale = np.einsum("rkw,rwn->rkn", pulse, basis)
    residual = pulse-np.einsum("rkn,rwn->rkw", scale, basis)
    scores, amplitude = _profiles(images, residual, bands)
    training = scores[:2, ::2].mean((0, 1))
    allowed = abs(OFFSETS-OFFSETS[k]) >= 2.
    rival = int(np.argmax(np.where(allowed, abs(training), -1.)))
    samples = amplitude[2:, 1::2, rival].mean(0)*np.sign(training[rival])
    verdict = _votes(samples)
    # A well-reproduced reversal or another comparably sized step leaves
    # the outer edge ambiguous even if the first peak alone is convincing.
    reversal = bool(training[rival]*reference < 0.)
    return dict(opposite=reversal, **verdict)


def _eye(frames, name, rows, line, fold, bands):
    span = line-fold
    direction = float(np.sign(span.mean()))
    sweep = np.abs(line[0]-line[1])
    result = dict(pairs=len(bands), sweep_px=float(np.median(sweep)))
    if np.min(span*direction) <= 0.:
        return dict(result, status="crossed_fold")
    if (np.median(sweep) < .5 or np.ptp(np.rint(line)) == 0.):
        return dict(result, status="column_degenerate")
    radius = int(np.ceil(.5*sweep.max()))+7
    cols = np.rint(line.mean(0)).astype(int)[:, None]+np.arange(-radius, radius+1)
    if (np.any(cols < 0) or np.any(cols >= SHAPE[1]) or
            np.min((cols[None]-fold[..., None])*direction) <= 1.):
        return dict(result, status="incomplete_aperture")
    images, distinct, unique = _stack(frames, name, rows, cols)
    result.update(min_distinct=distinct, distinct_total=unique)
    if distinct < 2:
        return dict(result, status="no_temporal_dither")
    if unique != len(frames):
        return dict(result, status="repeated_local_pattern")
    pulse = _templates(cols, line, direction)
    scores, amplitude = _profiles(images, pulse, bands)
    training = scores[:2, ::2].mean((0, 1))
    k = int(np.argmax(abs(training)))
    sign = int(np.sign(training[k]))
    if not sign or abs(OFFSETS[k]) > 3.:
        return dict(result, status="no_local_peak")
    # No candidate position, polarity or template selection from held groups.
    evidence = _votes(amplitude[2:, 1::2, k].mean(0)*sign)
    result.update(held=evidence, polarity=sign)
    if not evidence["supported"]:
        return dict(result, status="not_reproduced")
    # Temporal repeats and leave-one-height-out ranges are sensitivity
    # checks. Never count these overlapping statistics as independent votes.
    groups = np.stack([scores[:, i::2].mean(1) for i in (0, 1)], axis=1)
    result["temporal_agreement"] = int(np.count_nonzero(sign*groups[:, :, k] > 0.))
    if result["temporal_agreement"] != 8:
        return dict(result, status="temporal_conflict")
    held = scores[2:, 1::2].mean(0)
    profiles = np.vstack((training, groups.reshape(-1, len(OFFSETS)), held.mean(0),
                          (held.sum(0)-held)/(len(held)-1)))
    peaks = OFFSETS[(sign*profiles).argmax(1)]
    low, high = float(peaks.min()-HALF_BIN), float(peaks.max()+HALF_BIN)
    result["range_width_px"] = high-low
    if low <= OFFSETS[0] or high >= OFFSETS[-1] or high-low > 2.:
        return dict(result, status="unstable_position")
    rival = _rival(images, pulse, bands, k, sign)
    result.update(rival=rival)
    if rival["supported"] and (rival["opposite"] or rival["dn"] >= evidence["dn"]):
        return dict(result, status="competing_step")
    return dict(result, status="repeated_step", interval_px=[low, high],
                offset_px=float(OFFSETS[k]))


def _depth(frames, p, c, edge, rows, line, fold, bands, eyes):
    """Look for a separate native Q6 termination in the two held blocks.

    Match both projections with the SAME source pixel's raw disparity. These
    are not two independent reverse maps. Do not treat invalid or occluded
    pixels as far background. The Q6 votes never pick the photometric peak.
    """
    direction = np.sign(line-fold)
    if not np.all(direction == direction.flat[0]):
        return dict(status="stereo_conflict")
    s = float(direction.flat[0])
    # Heights unused for choosing the step, sorted back into image order.
    held = bands % 2 == 1
    y = rows[:, held].ravel()
    order = np.argsort(y)
    y = y[order]
    outer = line[:, :, held].reshape(2, -1)[:, order]
    seam = fold[:, :, held].reshape(2, -1)[:, order]
    offsets = np.array([eyes[name]["offset_px"] for name in EYES])
    xleft, xright = outer+s*offsets[:, None]
    # Disparity on a plane is affine. Allow the measured line to displace
    # along the face. Predicted disparity change follows the known gradient.
    normal = np.cross(p[edge]-p[0], p[1]-p[0])
    depth_scale = normal@p[0]
    if abs(depth_scale) <= 1.e-9*np.linalg.norm(normal):
        return dict(status="grazing_plane")
    slope = c["baseline_mm"]*normal[0]/depth_scale
    nominal = outer[0]-outer[1]
    expected = nominal+s*offsets[0]*slope
    mismatch = float(np.max(abs(xleft-xright-expected)))
    out = dict(held_rows=len(y), stereo_residual_px=mismatch)
    if mismatch > 1. or np.min(expected-c["d_cx"]) <= 0. or np.max(expected) >= 96.:
        return dict(out, status="stereo_conflict")
    # Scan the union of both eye bands. The right mate of a closer occluder
    # can be on the edge even when its left projection lies far outside it.
    xlo = int(np.floor(min(xleft.min(), xright.min())))-17
    xhi = int(np.ceil(max(xleft.max(), xright.max()+96.)))+18
    x = np.arange(max(0, xlo), min(SHAPE[1], xhi))
    pred = nominal[:, None]+slope*(x-outer[0, :, None])
    sl = s*(x-xleft[:, None])
    tally = np.zeros((2, 5, len(y)), dtype=np.int16)
    for t, frame in enumerate(frames[16:]):
        strip = frame[y[:, None], x]
        q = strip["disp_q"]
        d = q/64.
        valid = ((q > 0) & (q < 6144) & (d > c["d_cx"]) &
                 ((strip["conf"] & 0xd2) == 0xc2))
        xr = x-d
        valid &= (xr >= 0.) & (xr <= SHAPE[1]-1)
        sr = s*(xr-xright[:, None])
        same = valid & (abs(d-pred) <= .75)
        both_inside = ((sl >= -10.) & (sl <= -1.5) & (sr <= -1.) &
                       (s*(x-seam[0, :, None]) > 1.) & (s*(xr-seam[1, :, None]) > 1.))
        margin = np.minimum(sl, sr)
        inside = same & both_inside
        far = (valid & ~same & (d < expected[:, None]-1.) &
               (margin >= 2.) & (margin <= 16.))
        # Do not call a short transition in the ZNCC11 footprint a wall.
        extended = same & (margin >= 6.) & (margin <= 12.)
        near_band = ((sl >= -4.) & (sl <= 8.)) | ((sr >= -4.) & (sr <= 8.))
        occluding = valid & ~same & near_band & (d > expected[:, None]+1.)
        inner_ok, far_ok = inside.sum(1) >= 2, far.sum(1) >= 2
        # Marginal majorities in the same block can overlap on only two
        # exposures. Require synchronized exit witnesses on the same rows.
        tally[t//8] += np.stack((inner_ok, far_ok, inner_ok & far_ok,
                                 extended.sum(1) >= 3, occluding.sum(1) >= 2))
    interior, farther, paired = (tally[:, :3] >= 5).all(0)
    continued, nearer = (tally[:, 3:] >= 4).any(0)
    thirds = np.linspace(y[0], y[-1]+1, 4)
    sector = [int(np.sum(paired & (y >= lo) & (y < hi)))
              for lo, hi in zip(thirds[:-1], thirds[1:])]
    out.update(interior_rows=int(interior.sum()), far_rows=int(farther.sum()),
               paired_rows=int(paired.sum()), paired_thirds=sector,
               continued_rows=int(continued.sum()), nearer_rows=int(nearer.sum()))
    if nearer.sum() >= 2:
        return dict(out, status="occluder")
    if continued.sum() >= 2:
        return dict(out, status="continuation")
    if min(sector) < 2:
        return dict(out, status="photometric_only")
    return dict(out, status="supported_line")


def _edge(frames, p, c, view, edge):
    paired = _pairs(view, edge)
    report = dict(eyes={}, depth=dict(status="withheld"))
    if paired is None:
        return dict(report, status="insufficient_aperture")
    rows, line, fold, bands = paired
    for i, name in enumerate(EYES):
        report["eyes"][name] = _eye(frames, name, rows, line[i], fold[i], bands)
    count = sum(eye["status"] == "repeated_step" for eye in report["eyes"].values())
    if count < 2:
        return dict(report, status="single_eye" if count else "unresolved")
    report["depth"] = _depth(frames, p, c, edge, rows, line, fold, bands, report["eyes"])
    return dict(report, status=report["depth"]["status"])


def inspect(frames, cam, points):
    """Return only a numerical diagnostic of two nominated vertical edges.

    frames: 32 independently captured immutable VGA DTYPE arrays in time order.
    cam: measure.camera() intrinsics. points: flank.solve() box["corners"] in
    rectified left coordinates, nominated on only the first eight exposures.
    The caller MUST already have certified uninterrupted same-generation,
    independently paired exposures and stationary content on both eyes.
    This function cannot see generation, frame counters or wire diagnostics.

    interval_px: observed repeatability envelope in horizontal pixels from
    the nominated line, positive toward the outside. Not a confidence bound.
    supported_line: repeated bilateral step with a local native depth exit.
    No output, including this status, certifies a parcel, pose or dimension.
    """
    p, c, view = _inputs(frames, cam, points)
    return dict(schema="dim-contour-1", diagnostic_only=True, edges={
        f"{edge}-{edge+1}": _edge(frames, p, c, view, edge) for edge in (2, 4)
    })
