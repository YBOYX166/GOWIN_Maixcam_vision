"""External metric reference and bounds. No image detector, fit or device access."""
from dataclasses import dataclass
from math import acos, cos, degrees, hypot, isfinite, pi, sin, sqrt


TOLERANCE = .01   # Illustrative centre-Z budget; not a competition approval.


def _finite(value):
    return type(value) in (int, float) and isfinite(value)


@dataclass(frozen=True)
class Tape:
    """Independent tape survey in mm.

    origin_xyz_mm points FROM the LEFT rectified optical centre TO the actual
    tape datum (e.g. midpoint of the lens fronts) in left rectified XYZ. Its
    bound must include uncertainty in the lens centres and axis alignment.
    The height bound applies separately to both height readings.
    """
    horizontal_mm: float
    camera_height_mm: float
    board_height_mm: float
    origin_xyz_mm: tuple
    independent: bool = False
    horizontal_bound_mm: float | None = None
    each_height_bound_mm: float | None = None
    origin_bound_mm: float | None = None
    target_bound_mm: float | None = None
    ray_bound_mrad: float | None = None

    def __post_init__(self):
        if (type(self.independent) is not bool or type(self.origin_xyz_mm) is not tuple
                or len(self.origin_xyz_mm) != 3 or
                not all(_finite(v) for v in (self.horizontal_mm, self.camera_height_mm,
                        self.board_height_mm, *self.origin_xyz_mm)) or
                self.horizontal_mm <= 0 or min(self.camera_height_mm, self.board_height_mm) < 0):
            raise ValueError("invalid_tape_geometry")
        if any(v is not None and (not _finite(v) or v < 0.) for v in self.errors):
            raise ValueError("invalid_tape_bounds")

    @property
    def errors(self):
        return (self.horizontal_bound_mm, self.each_height_bound_mm, self.origin_bound_mm,
                self.target_bound_mm, self.ray_bound_mrad)

    def reference(self, ray):
        """Intersect a unit camera ray and a sphere about the physical datum.

        Bounds apply worst-case signs without assuming independent Gaussian noise.
        A missing or zero allowance is *not* interpreted as perfect accuracy.
        """
        x, y, z = map(float, ray)
        norm = hypot(x, y, z)
        if not isfinite(norm) or z <= 0.:
            raise ValueError("invalid_centre_ray")
        theta = acos(min(1., z/norm))
        result = dict(horizontal_mm=self.horizontal_mm, ray_off_axis_deg=degrees(theta),
                      status="independent_scale_unavailable", verified_metric=False)
        if not self.independent or any(v is None or v == 0. for v in self.errors):
            return result
        dr, dh, dm, dt, ray_mrad = self.errors
        a = ray_mrad * .001
        r, h = self.horizontal_mm, abs(self.camera_height_mm-self.board_height_mm)
        rho = hypot(r, h)
        rho_lo = hypot(max(0., r-dr), max(0., h-2*dh))-dm-dt
        rho_hi = hypot(r+dr, h+2*dh)+dm+dt
        m = hypot(*self.origin_xyz_mm)
        result.update(tape_slant_mm=rho, ray_bound_rad=a)
        if theta+a >= pi/2. or rho_lo <= m or r <= dr:
            return dict(result, status="unbounded_reference")
        p = sum(v*w for v, w in zip(self.origin_xyz_mm, (x, y, z), strict=True))/norm
        dp = 2*m*sin(a/2.)

        def distance(radius, dot):
            return dot + sqrt((radius-m)*(radius+m) + dot*dot)

        # For rho > |origin|, the positive root is increasing in rho and p.
        centre = distance(rho, p)
        lo = distance(rho_lo, max(-m, p-dp))*cos(theta+a)
        hi = distance(rho_hi, min(m, p+dp))*cos(max(0., theta-a))
        if not (0. < lo <= centre*cos(theta) <= hi and isfinite(hi)):
            raise ValueError("invalid_reference_interval")
        # Best possible worst-case relative error for any fixed Z estimate.
        minimum = (hi-lo)/(hi+lo)
        return dict(result, status="bounded" if minimum < TOLERANCE else "reference_too_wide",
                    left_range_mm=centre, axial_mm=centre*cos(theta), axial_interval_mm=[lo, hi],
                    minimax_reference_pct=100.*minimum)


def compare(reference, fb, d, allowance):
    """Compare one observed disparity interval with the independent ruler."""
    out = dict(d_px=d, d_allowance_px=allowance)
    if not 0. <= allowance < d:
        return dict(out, status="unbounded_disparity")
    measured = fb/d
    low, high = fb/(d+allowance), fb/(d-allowance)
    out.update(observed_z_mm=measured, observed_z_interval_mm=[low, high])
    if reference["status"] != "bounded":
        return dict(out, status=reference["status"])
    z = reference["axial_mm"]
    lo, hi = reference["axial_interval_mm"]
    lower, upper = low/hi-1., high/lo-1.
    if lower > TOLERANCE or upper < -TOLERANCE:
        status = "outside_1pct"
    elif lower >= -TOLERANCE and upper <= TOLERANCE:
        status = "inside_observed_1pct"
    else:
        status = "unresolved_precision"
    return dict(out, status=status, delta_mm=measured-z, signed_error_pct=100.*(measured/z-1.),
                observed_error_interval_pct=[100.*lower, 100.*upper],
                expected_d_px=fb/z, d_error_px=d-fb/z)


def separate(reports, channel):
    """Feasible offset and relative scale under y = a + b*x, b positive.

    An interval for each observed d and expected d contributes a strip in
    (a,b). Intersect all strips. No distances supplied to the optical fit.
    """
    if len(reports) < 3:
        return dict(status="need_three_placements")
    identity = ("model_id", "source", "review_sha256", "hardware_build", "cfg_epoch", "calib_id")
    if len({tuple(r.get(k) for k in identity) for r in reports}) != 1:
        raise ValueError("mixed_camera_or_grid")
    intervals = []
    for report in reports:
        ref = report["reference"]
        data = report["channels"][channel]
        if ref["status"] != "bounded" or "observed_error_interval_pct" not in data:
            return dict(status="unusable_reference_or_observation")
        zmin, zmax = ref["axial_interval_mm"]
        fb, d, e = report["fb_mm_px"], data["d_px"], data["d_allowance_px"]
        intervals.append((fb/zmax, fb/zmin, d-e, d+e))
    # At least three disjoint ruler intervals; repeated exposures do not count.
    distinct, end = 0, -1.
    for xlo, xhi, _, _ in sorted(intervals, key=lambda v: v[1]):
        if xlo > end:
            distinct += 1
            end = xhi
    if distinct < 3:
        return dict(status="insufficient_distance_diversity")
    lower, upper = 0., float("inf")
    for _, xhi, ylo, _ in intervals:
        for xlo, _, _, yhi in intervals:
            # ylo_i - b*xhi_i <= yhi_j - b*xlo_j
            k, value = xhi - xlo, ylo - yhi
            if k > 0.:
                lower = max(lower, value/k)
            elif k < 0.:
                upper = min(upper, value/k)
            elif value > 0.:
                return dict(status="inconsistent_affine_model")
    if not isfinite(upper) or upper < lower or upper <= 0.:
        return dict(status="inconsistent_affine_model")
    offset_lo = max(ylo-upper*xhi for _, xhi, ylo, _ in intervals)
    offset_hi = min(yhi-lower*xlo for xlo, _, _, yhi in intervals)
    return dict(status="diagnostic_only", distinct_ranges=distinct,
                offset_interval_px=[offset_lo, offset_hi],
                scale_interval_pct=[100.*(lower-1.), 100.*(upper-1.)],
                zero_offset_possible=offset_lo <= 0. <= offset_hi,
                unit_scale_possible=lower <= 1. <= upper,
                nominal_pair_possible=all(ylo <= xhi and xlo <= yhi
                                          for xlo, xhi, ylo, yhi in intervals),
                correction_usable=False)
