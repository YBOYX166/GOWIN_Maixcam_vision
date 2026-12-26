"""Analytic tests by default. --receipts rechecks archived development numbers only."""
from hashlib import sha256
import math
from pathlib import Path
import sys
import unittest

import dev_roll as d
import refcheck_floor as floor
import refcheck_cone as cone
from refcheck_score import decompose

np = d.np
CAM = dict(fx=635., fy=624., cx=306., cy=243., d_cx=-.25, baseline_mm=32.)
RIG = np.array([.5*CAM["baseline_mm"], 0., 0.])


def object_fixture(yaw, roll=.03):
    a, b = math.cos(.4), math.sin(.4)
    c, s = math.cos(roll), math.sin(roll)
    up, across, onward = np.array([[s*a, -c*a, -b], [c, s, 0.], [s*b, -c*b, a]])
    u = math.cos(yaw)*across + math.sin(yaw)*onward
    w = math.cos(yaw)*onward - math.sin(yaw)*across
    center = RIG-385.*up+1050.*onward
    points = np.array([center + (2*i-1)*160.*u + (2*j-1)*70.*w + k*230.*up
                       for i,j,k in np.ndindex(2, 2, 2)])
    projected = {}
    for i, key in enumerate(("left", "right")):
        q = points-2*i*RIG
        projected[key] = (q[:, :2]/q[:, 2:])*[CAM["fx"], CAM["fy"]] + \
                         [CAM["cx"]-i*CAM["d_cx"], CAM["cy"]]
    return up, 385.-RIG@up, points, projected


class Audit(unittest.TestCase):
    def test_left_right_ground_projection_and_yaw(self):
        for yaw in (0., .27, -.54, 1.41):
            up, left_h, corners, observed = object_fixture(yaw)
            self.assertAlmostEqual(floor.report(up, left_h, CAM)["h_rig_mm"], 385.)
            out = floor.floor_rays(observed, up, left_h, CAM)
            np.testing.assert_allclose(out, [[1050., 230.]]*2, rtol=0, atol=1.e-9)
            self.assertAlmostEqual(np.linalg.norm(corners.mean(0)-RIG), math.hypot(1050., 270.))

    def test_center_and_perimeter(self):
        up, _, corners, _ = object_fixture(0.)
        p = floor.perimeter(corners, up, RIG)
        self.assertAlmostEqual(p["bottom_center_mm"], 1050.)
        for name in ("near_ray_mm", "near_point_mm", "near_face_center_mm"):
            self.assertAlmostEqual(p[name], 980.)
        self.assertAlmostEqual(p["near_corner_mm"], math.hypot(980., 160.))
        oblique = floor.perimeter(object_fixture(.57)[2], up, RIG)
        self.assertAlmostEqual(oblique["bottom_center_mm"], 1050.)
        self.assertLess(oblique["near_point_mm"], oblique["near_ray_mm"])

    def test_plane_from_sparse_codes(self):
        n, left_h, _, _ = object_fixture(.7)
        uv = np.mgrid[30:600:23, 110:460:18].reshape(2, -1).T
        rays = floor.ray(CAM, uv)
        values = -CAM["fx"]*CAM["baseline_mm"]*(rays@n)/left_h
        values = np.rint(values*64.)/64.
        values[::4] += 4.
        normal, height, report = floor.solve(rays, values, CAM)
        self.assertLess(floor.angle(normal, n), .02)
        self.assertLess(abs(height-left_h), .1)
        self.assertEqual(report["supported"], len(values)-len(values[::4]))

    def test_additive_partition(self):
        z = decompose(270., 1050., 385., 1050., 230., 385., 230., 0.)
        self.assertEqual(sum(abs(t) for t in z["components_mm"].values()), 0.)
        z = decompose(266., 1024., 385., 1050., 230., 390., 242., 3.)
        self.assertAlmostEqual(sum(z["components_mm"].values()),
                               math.hypot(266.,1024.)-math.hypot(270.,1050.))
        self.assertGreater(z["components_mm"]["camera_height"], 0.)
        for key in ("ground_radius", "contact", "object_height"):
            self.assertLess(z["components_mm"][key], 0.)

    def test_two_temporal_halves_native_codes_only(self):
        frames = []
        for i in range(8):
            q = np.array([[1088+i, 1088+i, 1088+i, 1088+i, 1088+i]], dtype="u2")
            # Keep only the first pixel with support in both temporal halves.
            c = np.array([[2, 2 if i < 5 else 0, 2 if i > 2 else 0, 18, 0]], dtype="u1")
            frames.append(dict(disp_q=np.pad(q, ((0,0), (25,0))),
                               conf=np.pad(c, ((0,0), (25,0)))))
        x, _, _, _, q = floor.field(frames, CAM)
        np.testing.assert_equal(x, [25])
        self.assertEqual(q[0]+CAM["d_cx"], 1091./64.)

    def test_diagonal_envelope_with_perturbed_vertices(self):
        rng = np.random.default_rng(86421)
        for yaw in np.linspace(-1.5, 1.5, 17):
            up, _, _, observed = object_fixture(yaw)
            exact = cone.slope_bounds(cone.rays(observed, CAM, 0.), up)
            np.testing.assert_allclose(385.*exact, [1050., 1050.], atol=1.e-8)
            for eye in observed.values():
                angle = rng.uniform(0., 2.*np.pi, size=8)
                eye += 4.*np.column_stack([np.cos(angle), np.sin(angle)])
            rays = cone.rays(observed, CAM)
            tested = cone.audit(rays, up, 385., 1050., CAM["baseline_mm"])
            self.assertLessEqual(tested["min_r_offset_mm"], 1.e-7)
            self.assertLessEqual(tested["min_tilt_deg"], 1.e-7)
            wrong = cone.audit(rays, up, 385., 690., CAM["baseline_mm"])
            self.assertGreater(wrong["relaxed_min_tilt_deg"], 3.)
            self.assertIsNone(cone.slope_bounds(rays, -up))


def archived():
    """Verify the specific published audit, without loading a single image."""
    names = (
        ("refcheck_selection_20261226_213040_070072.json",
         "cf23ebf44165cf185e3fe48dc2c12b0745321ee46249763d81d7c9d22cd4be1a"),
        ("refcheck_measure_20261226_213059_866841.json",
         "9734e4bc8f07d55d9e538bc208481ae461c95b324e6b659ff0f2ff3a7f2678cf"),
        ("refcheck_score_20261226_213315_012277.json",
         "37cb332c692148a77d8171a5b1023bd75f689a22301ff3943afb11afd7ef686f"),
        ("refcheck_cone_20261226_213851_927206.json",
         "9bff800454f18d5590e218534c67ec51817d723ef2a18af89515d03337f9120e"),
    )
    for name, expected in names:
        d.require(cone.identity(name) == expected, "different reference audit")
    selection, measurements, scores, limits = [d.read(name) for name, _ in names]
    d.require(measurements["selection"] == names[0][0] and
              measurements["roster_sha"] == names[0][1] and
              scores["measurement"] == names[1][1] and limits["score"] == names[2][1] and
              limits["radius"] == cone.RADIUS, "broken audit chain")
    d.require(selection["prediction"] == measurements["prediction"] == scores["prediction"]
              == cone.identity(cone.SOURCE) and
              selection["scores"] == scores["scores"] == cone.identity(cone.SCORES),
              "different E97 reference")
    for row in (measurements, scores, limits):
        d.require(row["development_only"] and not any(row[k] for k in
                  ("blind", "deployable", "hardware")), "wrong split")
    code = dict(measurements["source"])
    code.update({"verification/v19_verify/refcheck_"+k+".py": v for k, v in (
        ("select", selection["script"]), ("score", scores["source"]), ("cone", limits["source"]))})
    for name, expected in code.items():
        path = d.ROOT/Path(name)
        d.require(path.resolve(strict=True) == path and d.ROOT/"verification" in path.parents
                  and sha256(path.read_bytes()).hexdigest() == expected, "audit source changed")
    pred, old = cone.previous(cone.SOURCE, cone.SCORES)
    cohort = [row for row in old["rows"] if row["role"] == "measured"]
    d.require(selection["selection"] == {r["source"]: r["role"] for r in old["rows"]
              if r["role"] in ("measured", "empty")} and
              set(measurements["rows"]) == set(selection["selection"]),
              "different observation roster")
    cam = measurements["camera"]
    totals = []
    for row, info, bounds in zip(cohort, scores["results"], limits["rows"], strict=True):
        key = row["source"]
        plane = measurements["rows"][key]
        h, r, height = (info[k] for k in ("ruler_h_mm", "ruler_r_mm", "entry_H_mm"))
        ref = math.hypot(r, h-.5*height)
        d.require(row["tier"] == info["tier"] and
                  info["original_signed_pct"] == row["refine"]["signed_pct"] and
                  abs(ref-row["refine"]["truth"][-1]) <= .000501 and
                  abs(pred["rows"][key]["refine"]["rig_range_mm"]-ref-
                      sum(info["components_mm"].values())) < 1.e-6, "range partition")
        points = cone.rays(pred["rows"][key]["auto"], cam)
        for kind, normal in (("original", plane["original"]["normal"]), ("re_fit", plane["normal"])):
            test = cone.audit(points, normal, h, r, cam["baseline_mm"])
            saved = bounds[kind]
            d.require(test is not None and saved is not None and set(test) == set(saved),
                      "missing projection bound")
            for field, v in test.items():
                np.testing.assert_allclose(v, saved[field], rtol=0., atol=1.e-7)
        base = bounds["original"]
        totals.append((info["tier"], info["original_signed_pct"][-1],
                       base["min_r_offset_mm"], base["relaxed_min_tilt_deg"]))
    print("PASS 4 sealed receipts, 2 E97 controls,", len(code), "source hashes,",
          len(totals), "range partitions and", 2*len(totals), "projection bounds")
    print("tier_mm signed_range_pct min_radius_difference_mm relaxed_normal_gap_deg")
    for tier, err, gap, tilt in sorted(totals):
        print(f"{tier} {err:+.2f} {gap:.2f} {tilt:.3f}")


if __name__ == "__main__":
    if sys.argv[1:] == ["--receipts"]:
        archived()
    else:
        unittest.main()
