"""Stereo projected corners with local radiance elimination.

The contour of a box is a set of junctions. At each observable junction we
render the angular sectors of the box plus the exterior with an optical PSF.
Per-sector unknown grey levels are nuisance variables. Only displacements
that remain observable after eliminating them contribute. Left and right
junctions are estimated separately, then constrain one rigid cuboid in 3D.
All source images stay in memory.
"""
from dataclasses import dataclass
import numpy as np
from scipy.special import ndtr

from geometry_v11 import measure
from geometry_v11.joint import lines, bundle
from geometry_v11.optics import projective as pg
from geometry_v11.panels import need
from geometry_v11.quality import visibility, solid_evidence


@dataclass
class Corner:
    vertex: int
    target: np.ndarray
    precision: np.ndarray


def _angles(uv, vertex, facing):
    # A cubic vertex has 0 to 3 visible incident faces. Each face occupies
    # the positive wedge between the projected rays to its two neighbours.
    incident = []
    minimum = np.inf
    for k, bit in enumerate(lines.BITS):
        if not facing[int(bool(vertex & bit)), k]:
            continue
        rays = uv[vertex ^ lines.BITS[lines.BITS != bit]] - uv[vertex]
        lengths = np.linalg.norm(rays, axis=1)
        if min(lengths) < 10.:
            return None
        minimum = min(minimum, min(lengths))
        normals = rays[:, ::-1] * [-1., 1.] / lengths[:, None]
        normals *= np.sign(np.sum(normals * rays[::-1], axis=1))[:, None]
        if np.min(np.linalg.norm(normals, axis=1)) < .9:
            return None
        incident.append(normals)
    if not incident:
        return None
    return np.stack(incident), minimum


def _design(projection, angles, shift, sigma):
    """Integrated local step response and its two translation derivatives."""
    z = (projection - (angles @ shift)) / sigma
    phi = ndtr(z)
    g = -np.exp(-.5 * z*z) / (np.sqrt(2.*np.pi) * sigma)
    hit = phi[:, :, 0]*phi[:, :, 1]
    dh = np.einsum('isk,skj->isj', g * phi[:, :, ::-1], angles)
    if len(angles) < 3:
        hit = np.column_stack((hit, 1.-hit.sum(1)))
        dh = np.concatenate((dh, -dh.sum(1, keepdims=True)), axis=1)
    else:
        # Interior Y-junction: there is no background sector.
        total = np.maximum(1.e-8, hit.sum(1, keepdims=True))
        hit /= total
        dh = (dh - hit[:, :, None]*dh.sum(1, keepdims=True)) / total[:, :, None]
    return hit, dh


def _fit(y, pixels, angles, weight, sigma=1.):
    projection = np.einsum('ij,skj->isk', pixels, angles)
    shift = np.zeros(2)
    # Stabilize the weak direction during search, then remove this prior
    # from the information matrix used by the rigid stereo solve.
    for _ in range(7):
        m, dm = _design(projection, angles, shift, sigma)
        w = weight
        for _pass in range(3):
            mtw = m.T * w
            h = mtw @ m
            if np.linalg.cond(h) > 500.:
                return None
            colors = np.linalg.solve(h, mtw @ y)
            diff = y - m @ colors
            noise = max(3., 1.48 * np.median(abs(diff)))
            w = weight / np.hypot(1., diff / (1.5 * noise))
        if np.ptp(colors) < 2. * noise:
            return None
        j = np.einsum('ikj,k->ij', dm, colors)
        # Schur-complement of the local colour block. Translating a compact
        # wedge can be indistinguishable from changing its colour.
        j -= m @ np.linalg.solve(h, mtw @ j)
        b = (j.T * w) / (noise * noise * 4.)
        information = b @ j
        step = np.linalg.solve(information + .25*np.eye(2), b @ diff - shift*.25)
        shift += step / max(1., np.linalg.norm(step))
        if np.linalg.norm(step) < .02:
            break
    if np.linalg.norm(shift) > 3. or np.linalg.norm(step) > .4:
        return None
    return shift, .5*(information + information.T)


def _one(eye, uv, vertex, facing):
    a = _angles(uv, vertex, facing)
    if a is None:
        return None
    angles, extent = a
    r = min(15., .34*extent)
    if r < 6.:
        return None
    v = uv[vertex]
    lo = np.floor(v-r).astype(int)
    hi = np.ceil(v+r).astype(int)
    if np.any(lo < 1) or np.any(hi >= np.array(eye.shape[::-1])-1):
        return None
    y, x = np.mgrid[lo[1]:hi[1]+1, lo[0]:hi[0]+1]
    pixels = np.column_stack((x.ravel(), y.ravel())) - v
    dist = np.linalg.norm(pixels, axis=1)
    valid = dist < r
    # At the junction centre the half-plane product approximates the exact
    # 2-D PSF poorly when the incident edges are nearly parallel.
    weight = np.minimum(1., (dist/2.5)**2) * np.exp(-.5*(dist/(.7*r))**2)
    return _fit(eye[y,x].ravel().astype(float)[valid], pixels[valid], angles, weight[valid])


def _corners(eyes, uv, facing):
    for vertex in range(8):
        pair = [_one(eye, pixels, vertex, facing)
                for eye, pixels in zip(eyes, uv, strict=True)]
        if any(out is None for out in pair):
            continue
        delta, info = zip(*pair, strict=True)
        # Common subspace support. If a direction is observable in one eye
        # only, the harmonic information in this direction is negligible.
        covariance = np.linalg.inv(np.asarray(info)+.001*np.eye(2))
        shared = np.linalg.inv(.5*covariance.sum(0) + np.eye(2)*.45**2)
        lam, directions = np.linalg.eigh(shared)
        mismatch = abs((delta[0]-delta[1]) @ directions)
        supported = (mismatch <= 1.25) & (lam > .15)
        if not np.any(supported):
            continue
        precision = (directions * np.where(supported, lam, 0.)) @ directions.T
        yield Corner(vertex, uv[:, vertex] + np.array(delta), precision)


def _normal(pose, cues, observed, chart, anchor, sigma):
    # Local linearization in pixels, disparity, rotation and side spans.
    p, dp, dn = pose.differential()
    uv, du = pg.optical(pose.cam, p, dp)
    residual = ((uv-anchor)/sigma).ravel()
    jac = du.reshape(-1,9)/sigma
    h, rhs = jac.T @ jac, -jac.T @ residual
    cost = .5*residual @ residual
    for cue in cues:
        r = uv[:,cue.vertex] - cue.target
        g = du[:,cue.vertex]
        jt = np.einsum("eki,kl->iel", g, cue.precision)
        robust = np.sqrt(1.+np.einsum("ek,kl,el", r, cue.precision, r)/4.)
        h += jt.reshape(9,4) @ g.reshape(4,9) / robust
        rhs -= jt.reshape(9,4) @ r.ravel() / robust
        cost += 4.*(robust-1.)
    for measured, j, weights, step in (
        (*pg.native(pose, observed, p, dp, dn), observed.inverse_sigma**2, .12),
        (*pg.ground(chart, pose, p, dp, dn, direction=.009), np.ones(4), 1.5)):
        robust = np.hypot(1., measured/step)
        jt = j.T * (weights/robust)
        h += jt @ j
        rhs -= jt @ measured
        cost += step**2 * (weights @ (robust-1.))
    return cost, h, rhs


def _joint(seed, cues, data, chart, uv):
    pose = seed
    before, h, rhs = _normal(seed, cues, data, chart, uv, 1.8)
    current = before
    for _ in range(8):
        step = np.linalg.solve(h + np.diag(.001*np.diag(h)), rhs)
        if np.max(abs(step)) < .0001:
            break
        trial = pose.step(step)
        cost, h, rhs = _normal(trial, cues, data, chart, uv, 1.8)
        if cost >= current:
            break
        pose, current = trial, cost
    return pose, before-current


def _solve(frames, cam, seed_state, info):
    need(seed_state is not None, "no_seed")
    seed = pg.Pose.read(seed_state.proposal["corners"], cam)
    chart, ev = seed_state.chart, seed_state.evidence
    pts = seed.points()
    native = bundle.quantized_observations(cam, pts, *ev.observed)
    uv = lines.projection(pts, cam)
    cues = list(_corners(ev.eyes, uv, lines.facing(pts, cam)))
    ids = np.array([c.vertex for c in cues], dtype=int)
    info.update(corners=len(cues), rank=sum(int(np.linalg.matrix_rank(c.precision)) for c in cues),
                planes=native.counts)
    need(len(cues) >= 3 and info["rank"] >= 5, "few_supported_corners")
    need(np.all(np.ptp(lines.COEFFICIENTS[ids], axis=0) == 1.), "unobserved_extent")
    pose, gain = _joint(seed, cues, native, chart, uv)
    new = pose.points()
    old_d, new_d = [float(np.median(abs(native.error(q, cam)))) for q in (pts, new)]
    motion = np.linalg.norm(lines.projection(new, cam) - uv, axis=2).max()
    info.update(gain=gain, shift=motion, disparity_before=old_d, disparity_after=new_d)
    need(gain > .01, "negligible_shift")
    need(motion < 3.5 and max(abs(np.log(seed.side/pose.side))) < .075, "excessive_shift")
    need(new_d < min(.32, old_d+.035), "worse_interior")
    need(np.linalg.norm(pose.axes[0]-chart.n) < np.deg2rad(4.), "inconsistent_support")
    result = measure.geometry(pose.side[[1,2,0]], new, cam)
    visibility.check(frames, cam, result)
    solid_evidence.outside(result, cam, ev.observed)
    if seed_state.zones is not None:
        seed_state.zones.disjoint(result)
    return result


def solve(frames, cam, maps, initial, baseline):
    """Use the hardware-calibrated radiance and native disparity of one burst."""
    info = {}
    try:
        return _solve(frames, cam, baseline, info), info
    except measure.NUMERIC as error:
        return dict(reason=str(error)[:88] or "unresolved_junctions"), info
