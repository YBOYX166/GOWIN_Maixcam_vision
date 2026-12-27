"""Dense optical reference, no Q6 input.

The reference starts at every *rectified* left pixel. Intersect its actual
ray with the target in metric coordinates. Project to the other physical
camera, check visibility, then invert the quantised right sampling surface.
This isolates geometric error from matching error.
"""
from target import require
from render import eyes, hit, W, H, cv2, np


def valid(uv):
    return ((uv[..., 0] >= 0) & (uv[..., 1] >= 0) &
            (uv[..., 0] < W-1) & (uv[..., 1] < H-1))


def project(camera, xy, z):
    """Physical point -> raw pixel with explicit five-term distortion."""
    xyz = np.empty((*xy.shape[:-1], 3), np.float64)
    xyz[..., :2], xyz[..., 2] = xy-camera.c[:2], z-camera.c[2]
    native = xyz @ camera.a
    require(native[..., 2].min() > 1., "ray behind lens")
    x, y = (native[..., i]/native[..., 2] for i in range(2))
    k1, k2, p1, p2, k3 = camera.d.ravel()
    radius = x*x + y*y
    radial = 1.+(k1+(k2+k3*radius)*radius)*radius
    xx = x*radial + 2*p1*x*y + p2*(radius + 2*x*x)
    yy = y*radial + p1*(radius + 2*y*y) + 2*p2*x*y
    return np.stack((xx*camera.k[0, 0]+camera.k[0, 2],
                     yy*camera.k[1, 1]+camera.k[1, 2]), axis=-1)


def patch(uv, field):
    """Continuous bilinear surface through the actual Q4 raster sample sites."""
    # The float seed can lie just outside the raster even when the true
    # Q4 inverse is inside. A clipped *value* would have zero derivative
    # there. Extend the nearest cell's slope by up to one pixel during
    # iteration only. The final support test still forbids extrapolation.
    x = uv[..., 0].clip(-1., W)
    y = uv[..., 1].clip(-1., H)
    ix, iy = x.astype("i4").clip(0, W-2), y.astype("i4").clip(0, H-2)
    ax, ay = (x-ix)[..., None], (y-iy)[..., None]
    upper = field[iy, ix]*(1.-ax)+field[iy, ix+1]*ax
    lower = field[iy+1, ix]*(1.-ax)+field[iy+1, ix+1]*ax
    return (1.-ay)*upper + ay*lower


def invert(want, seed, field, supported):
    # A dense, independent inverse for this smooth, near-identity example.
    # No clamped boundary value is accepted as a valid result.
    uv = seed.copy()
    for _ in range(12):
        err = want - patch(uv, field)
        uv += err
    ok = valid(uv) & valid(want)
    near = np.floor(uv[ok]).astype(np.int32)
    x, y = near.T
    ok[ok] = (supported[y, x] & supported[y+1, x] &
              supported[y, x+1] & supported[y+1, x+1])
    diff = abs((want - patch(uv, field))[ok]).max(initial=0.)
    require(diff < 1.e-5, f"Q4 inverse did not converge on aperture, residual {diff}")
    return uv, ok, float(diff)


def calibration(ref, q4, tag, nominal):
    """All 921,600 rays including failed support. No disparity samples used."""
    f = ref.hardware["FX_INT"]
    centre = np.asarray([ref.hardware["CX_INT"], ref.hardware["CY_INT"]])
    left, right = eyes(ref, tag)
    ideal_l, ideal_r = eyes(ref, "matched")
    grid = q4.astype("f8") / 16.
    valid_l, valid_r = valid(grid[:, :, 0]), valid(grid[:, :, 1])
    accepted = np.zeros((H, W), bool)
    occluded = np.zeros_like(accepted)
    face = np.full((H, W), -1, "i1")
    actual = np.full((H, W), nominal, "f8")
    samples = np.empty((H, W, 4), "f8")
    worst = 0.
    for start in range(0, H, 32):
        sl = slice(start, min(start+32, H))
        y, x = np.mgrid[sl, :W]
        pixel = np.stack((x, y), -1)
        # The diagnostic frame is tied to the fitted virtual left axes.
        # First measure what a floating map for that calibration would see.
        ideal_uv = project(ideal_l, (pixel-centre)*(nominal/f), nominal)
        uv = grid[sl, :, 0]
        if tag == "carton":
            face[sl], xyz, _ = hit(left, uv, nominal)
            actual[sl] = xyz[..., 2]
            mate = project(right, xyz[..., :2], xyz[..., 2])
            other, other_xyz, _ = hit(right, mate, nominal)
            occluded[sl] = ((face[sl] != other) |
                            (np.abs(other_xyz[..., 2]-actual[sl]) > .02))
            # For an object the ideal map can hit a different face at a
            # silhouette. Never score this infinite-plane counterfactual.
            floating = np.zeros_like(pixel, dtype="f8")
        else:
            shadow = project(right, left.point(ideal_uv, nominal), nominal)
            floating = ideal_r.unit_z(shadow)*f + centre
            mate = project(right, left.point(uv, nominal), nominal)
        seed = ideal_r.unit_z(mate)*f + centre
        fitted, ok, diff = invert(mate, seed, grid[:, :, 1], valid_r)
        worst = max(worst, diff)
        accepted[sl] = valid_l[sl] & ok & ~occluded[sl]
        samples[sl, :, 0] = x - floating[..., 0]
        samples[sl, :, 1] = floating[..., 1] - y
        samples[sl, :, 2] = x - fitted[..., 0]
        samples[sl, :, 3] = fitted[..., 1] - y
    if tag == "matched":
        # The control uses the identical fitted physics. It must have no
        # differential error before fixed-point grid rounding.
        ground = -ref.optics["P2"][0][3]/nominal
        require(np.max(abs(samples[:, :, 0]-ground)) < 1.e-5 and
                np.max(abs(samples[:, :, 1])) < 1.e-5, "control projection")
    require(int(accepted.sum()) > .90*H*W, "not enough optical overlap")
    return dict(support=accepted, depth=actual, surfaces=face, occlusion=occluded,
                sample=samples, left_valid=valid_l, right_valid=valid_r, residual=worst)


def checks(ref):
    points = np.array([[0., 0.], [123., 2.], [798., 410.], [1240., 719.]])
    for tag in ("matched", "fitted", "drift_x", "drift_y"):
        for eye in eyes(ref, tag):
            xy = eye.point(points, 2000.)
            uv = project(eye, xy, 2000.)
            require(abs(uv-eye.native(xy, 2000.)).max() < 1.e-8 and
                    abs(uv-points).max() < 1.e-5, "probe camera round-trip")
    y, x = np.mgrid[:H, :W]
    ident = np.dstack((x, y)).astype("f8")
    test = np.array([[-1., 1.], [.13, .45], [637., 333.],
                     [1277.5, 717.9], [1278., 718.], [1279., 719.]])
    found, ok, diff = invert(test, test+.051, ident, valid(ident))
    require(ok.tolist() == [False, True, True, True, False, False] and
            np.max(abs(found[ok]-test[ok])) < 1.e-9 and diff < 1.e-9,
            "aperture inverse")
    return True


if __name__ == "__main__":
    from target import reference
    checks(reference())
    print("PASS analytic lens projection, subpixel inverse and aperture")
