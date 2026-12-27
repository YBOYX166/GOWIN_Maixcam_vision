"""Small geometric and observability checks. Synthetic inputs, no archives."""
import os
from pathlib import Path
import sys

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import cv2
import numpy as np

cv2.setNumThreads(1)
sys.path.insert(0, str(Path(__file__).resolve().parents[3]/"software"/"host_pc"))
from geometry_v11 import measure, panels
from geometry_v11.joint import lines
from geometry_v11.v20 import rim_scale
from udp_contest_v9 import DTYPE


def geometry(hd=False, *, frontal=False, depth=49., heading=26., ground_mm=915., aim_deg=16.):
    w, h, f = (1280, 720, 1143.) if hd else (640, 480, 586.)
    cam = dict(fx=f, fy=f+2., cx=w/2.-.75, cy=h/2.+.25, d_cx=.24,
               baseline_mm=30.4, width=w, height=h)
    pitch = cv2.Rodrigues(np.radians([0. if frontal else aim_deg, 0., 0.]))[0]
    yaw = cv2.Rodrigues(np.radians([0., 0. if frontal else heading, 0.]))[0]
    axes = np.array([[0.,-1.,0.], [1.,0.,0.], [0.,0.,1.]]) @ (pitch@yaw).T
    size = np.array([128., 222., depth])
    centre = pitch @ [0., (80. if frontal else 305.)-size[0]*.5, ground_mm+(.5*depth if frontal else 0.)]
    pts = centre + ((lines.COEFFICIENTS-.5)*size) @ axes
    return cam, axes, size, centre, pts


def scene(hd=False, *, gap=False, reject_all=False, wall_bias=0., disappear=False,
          frontal=False, depth=49., moving=False):
    cam, axes, size, centre, pts = geometry(hd, frontal=frontal, depth=depth)
    w, h, f = cam["width"], cam["height"], cam["fx"]
    biased = size + [2., -3., 0.]
    seed = centre + axes[0] + ((lines.COEFFICIENTS-.5)*biased) @ axes
    model = measure.geometry(biased[[1, 2, 0]], seed, cam)
    eyes = []
    scale = 3
    faces = []
    for side, fixed in zip(*np.nonzero(lines.facing(pts, cam)), strict=True):
        k = lines.BITS[fixed]*side
        a, b = lines.BITS[lines.BITS != lines.BITS[fixed]]
        faces.append((pts[k+np.array([0, a, a+b, b])], fixed))
    for eye in (0, 1):
        big = np.full((h*scale, w*scale), 89, np.uint8)
        for face, fixed in faces:
            uv = panels.project(face, cam, eye)
            polygon = np.rint(((uv+.5)*scale-.5)*16).astype("i")
            cv2.fillConvexPoly(big, polygon, (251, 148, 212)[fixed], shift=4)
        small = cv2.resize(big, (w,h), interpolation=cv2.INTER_AREA)
        eyes.append(cv2.GaussianBlur(small, (5, 5), .74))
    x = (np.arange(w)-cam["cx"])/cam["fx"]
    y = ((np.arange(h)-cam["cy"])/cam["fy"])[:,None]
    def plane(n, point):
        return cam["d_cx"] + f*cam["baseline_mm"]*(n[0]*x+n[1]*y+n[2])/(n@point)

    measured = plane(axes[0], pts[0])
    foreground = np.zeros((h,w), np.uint8)
    for face, fixed in faces:
        cover = np.zeros((h,w), np.uint8)
        cv2.fillConvexPoly(cover, np.rint(panels.project(face,cam)).astype("i"), 1)
        values = plane(axes[fixed], face[0])
        measured[cover != 0] = values[cover != 0]+wall_bias
        foreground |= cover
    ok = (measured > 0.) & (measured < 95.)
    if gap:
        ok[foreground != 0] = False
    if reject_all:
        ok[:] = False
    q = np.where(ok, np.rint(measured*64.), 65535).astype("u2")
    flags = np.where(ok, 0x82, 0x12).astype("u1")
    rng = np.random.default_rng(240016)
    frames = []
    for i in range(8):
        image = np.zeros((h,w), DTYPE)
        for key, eye in zip(("left", "right"), eyes, strict=True):
            noise = rng.integers(-1, 2, (h,w), dtype=np.int8)
            image[key] = (89 if disappear and key == "right" else eye) + noise
            if moving and i >= 4:
                image[key] = np.roll(image[key], 3, axis=1)
        image["disp_q"], image["conf"] = q, flags
        image.flags.writeable = False
        frames.append(image)
    return tuple(frames), cam, model, size[[1, 2, 0]]


def test(**kwargs):
    frames, cam, model, truth = scene(**kwargs)
    observation = rim_scale.inspect(frames, cam, model)
    proposals = observation.pop("proposals")
    print(kwargs, observation["line_count"], observation["upright_pairs"],
          observation["wall_votes"], observation["contact_votes"],
          observation["conflict"], observation["failures"])
    print("signed dimension differences mm", {name:np.round(np.asarray(measured["dims"])-truth, 3).tolist()
          for name, measured in (("seed", model), *proposals.items())})
    for measurement in proposals.values():
        assert measurement["accuracy_verified"] is False
        if not observation["full_axes_supported"] and observation["face_count"] == 1:
            assert abs(measurement["dims"][1]-model["dims"][1]) < 1.e-6
    return observation, proposals


def test_common_scale():
    # Scale ambiguity is exact. A wrong baseline and the corresponding
    # three-dimensional seed preserve every pixel and Q6 address.
    frames, cam, seed, _ = scene()
    factor = 1.03
    altered = dict(cam, baseline_mm=cam["baseline_mm"]*factor)
    other = measure.geometry(factor*np.asarray(seed["dims"]), factor*np.asarray(seed["corners"]), altered)
    for eye in ("left", "right"):
        np.testing.assert_allclose(seed[eye], other[eye], rtol=0., atol=1.e-10)
    diagnostics = [rim_scale.inspect(frames, c, m) for c, m in ((cam, seed), (altered, other))]
    first, second = [o["proposals"]["agreement"] for o in diagnostics]
    np.testing.assert_allclose(second["dims"], factor*np.asarray(first["dims"]), rtol=1.e-7)
    assert all(not p["accuracy_verified"] for p in (first, second))
    print("unchanged Q6 and contours with baseline error, height ratio",
          round(second["dims"][2]/first["dims"][2], 4))


def test_input_contract():
    frames, cam, seed, _ = scene()
    writable = frames[0].copy()
    for burst, config in ((frames[1:], cam), ((writable, *frames[1:]), cam),
                          (frames, dict(cam, height=720, width=1280))):
        try:
            rim_scale.inspect(burst, config, seed)
        except ValueError as exc:
            assert str(exc) == "immutable_native_burst"
        else:
            raise AssertionError("incomplete or incompatible evidence accepted")
    for swapped in (True, False):
        changed = []
        for item in frames:
            duplicate = item.copy()
            if swapped:
                duplicate["left"], duplicate["right"] = item["right"], item["left"]
            else:
                duplicate["conf"] = 0x12  # plausible Q6 bytes with a veto flag
            duplicate.flags.writeable = False
            changed.append(duplicate)
        result = rim_scale.inspect(changed, cam, seed)
        assert not result["proposals"] and result["supported_rig_range_mm"] is None


def main():
    for hd in (False, True):
        obs, proposals = test(hd=hd)
        assert obs["wall_votes"] and obs["contact_votes"] and "agreement" in proposals
        stress = next(v["offset_test"] for v in obs["evidence"] if v["wall"])
        assert stress["feasible_offsets"] == 2 and stress["delta_range_mm"] > 0.
        print("visible wall +/-0.2 px diagnostic", stress)
        assert abs(proposals["agreement"]["dims"][2] - 128.) < 1.5
        weak, contact = test(hd=hd, gap=True)
        assert not weak["wall_votes"] and weak["contact_votes"] and "contact" in contact
    disagree, _ = test(wall_bias=1.75)
    assert not disagree["wall_votes"]
    for args in (dict(reject_all=True), dict(disappear=True), dict(moving=True)):
        obs, proposals = test(**args)
        assert not proposals
    a, cam, first, _ = scene(frontal=True)
    b, _, second, _ = scene(frontal=True, depth=129.)
    assert all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))
    views = [rim_scale.inspect(a, cam, model) for model in (first, second)]
    assert all(not r["full_axes_supported"] and not r["centre_supported"] and
               r["supported_rig_range_mm"] is None and r["face_count"] == 1 for r in views)
    assert np.isclose(*[v["evidence"][0]["visible_range_mm"] for v in views])
    assert abs(first["rig_range_mm"]-second["rig_range_mm"]) > 39.
    print("identical pixels, different centre range mm",
          round(abs(first["rig_range_mm"]-second["rig_range_mm"]), 2))
    test_common_scale()
    test_input_contract()
    print("PASS synthetic local rulers")


if __name__ == "__main__":
    main()
