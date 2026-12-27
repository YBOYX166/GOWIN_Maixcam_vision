"""Independent six-edge proposal for a verified, stationary reference.

Inputs are the calibrated rays, trusted foreground Q6 codes and the measured
left/right background residuals of ONE pose. No previous fit is a prior.
"""
import cv2
import numpy as np
from scipy.optimize import least_squares

from geometry_v11 import measure, panels
from geometry_v11.field_lab import top
from geometry_v11.joint import bundle, lines
from geometry_v11.panels import need
from geometry_v11.quality import solid_evidence


def seed(chart, q, changed):
    count, ids = cv2.connectedComponents(cv2.dilate(changed.astype("u1"), np.ones((5,5), "u1")))
    need(count > 1, "no_foreground")
    sizes = np.bincount(ids[changed], minlength=count)
    label = int(sizes.argmax())
    need(sizes[label] >= 120 and sizes[label] > sizes.sum()*.5, "ambiguous_foreground")
    y, x = np.nonzero(changed & (ids == label))
    z = chart.F*chart.B/(q[y,x].astype(float)/64.-chart.cam["d_cx"])
    points = panels.rays(np.c_[x,y], chart.cam)*z[:,None]
    basis = panels.basis(points, chart.n)
    lo, hi = np.percentile(points@basis, [.5,99.5], axis=0)
    height = float(np.percentile(points@chart.n + chart.h, 90.))
    extents = np.r_[height, hi-lo]
    center = basis @ ((lo+hi)*.5) + chart.n*(height*.5-chart.h)
    edges = np.vstack([chart.n, basis.T])
    corners = center + ((lines.COEFFICIENTS-.5)*extents)@edges
    need(min(extents) > 0 and 0 < height < chart.h, "incomplete_surface")
    return measure.geometry(extents[[1,2,0]], corners, chart.cam)


def silhouette(eyes, match):
    result = []
    for im, (bg, _, _, noise) in zip(eyes, match.lights, strict=True):
        active = (abs(im-bg) > max(6., 3.*noise)) & match.valid
        density = cv2.morphologyEx(active.astype("u1"), cv2.MORPH_CLOSE, np.ones((3,3), "u1"))
        result.append(cv2.GaussianBlur(density.astype("f")*255., (5,5), .9))
    return tuple(result)


def line_solve(chart, images, q, changed, base):
    vertices = np.asarray(base["corners"])
    loc = bundle.Local(chart, vertices)
    edge = lines.extract(images, vertices, chart.cam, 12.)
    # A silhouette supplies no internal folds. Include only hull segments.
    outer = {tuple(sorted([i,j])) for i,j,outer in lines.visible(vertices, chart.cam) if outer}
    keep = np.array([tuple(sorted(pair)) in outer for pair in edge.edges])
    need(len(np.unique(edge.edges[keep], axis=0)) >= 5, "few_hull_edges")
    depth = bundle.quantized_observations(chart.cam, vertices, q, changed)
    need(sum(v > 0 for v in depth.counts) >= 2, "insufficient_q6_planes")

    def residual(x):
        candidate = loc.model(x)
        dist = edge.distance(lines.projection(candidate, chart.cam))[:, keep]
        dz = depth.error(candidate, chart.cam)*depth.inverse_sigma
        return np.r_[(dist/edge.spread[keep]).ravel(), dz, loc.prior(x, candidate)]

    result = least_squares(residual, np.zeros(9), loss="soft_l1", f_scale=.6,
                           max_nfev=30, x_scale="jac")
    need(result.success, "hull_not_converged")
    current = loc.model(result.x)
    step = lines.projection(current, chart.cam) - lines.projection(vertices, chart.cam)
    need(np.max(np.linalg.norm(step, axis=-1)) <= 12., "outside_silhouette_search")
    size = lines.basis(current)[1]
    return measure.geometry(size[[1,2,0]], current, chart.cam)


def rear_first_check(chart, q, stable, box):
    """Express the top patch from its nearer rim towards the more distant axis."""
    vertices = np.asarray(box["corners"])
    center = vertices.mean(axis=0)
    axes, sizes = lines.basis(vertices)
    eye = center - np.array([chart.B*.5, 0., 0.])
    near, far = np.argsort(np.abs(axes[1:] @ eye)) + 1
    indices = np.array([0, near, far])
    vectors = axes[indices]*sizes[indices, None]
    vectors[1:] *= np.where(vectors[1:] @ eye < 0., -1., 1.)[:, None]
    pts = center + (lines.COEFFICIENTS-.5) @ vectors
    top.roof_patch(chart, (q, stable), {"corners":pts})


def propose(chart, eyes, match, q, stable, changed):
    base = seed(chart, q, changed)
    shape = line_solve(chart, silhouette(eyes, match), q, changed, base)
    checked, detail = bundle.adjust(chart, eyes, q, changed, shape, steps=2)
    need(detail["lines"] >= 5 and detail["pixel_shift"] <= 4., "outside_local_basin")
    need(detail["native_after_px"] <= min(.28, detail["native_before_px"]+.045)
         and detail["optical_after_px"] < detail["optical_before_px"]
         and sum(v>0 for v in detail["tiles"]) >= 2 and detail["tiles"][0]>0,
         "unconfirmed_planes")
    checked = dict(checked, method="top")
    rear_first_check(chart, q, stable, checked)
    solid_evidence.check(checked, chart.cam, eyes, (q, stable))
    return checked
