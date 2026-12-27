"""Offline, nominal pre-capture geometry. No image, registry or device access.

Input dimensions only describe possible capture setups. This tool cannot
read, write, score, or alter any scene, calibration, pose, or station.
"""
from argparse import ArgumentParser
from itertools import combinations
from math import atan2, cos, degrees, radians, sin

from envelope import lines, np, width_and_support


def camera(mode, *, fx=None, fy=None, baseline_mm=30.4, d_cx=0., cx=None, cy=None):
    w, h, f = {"vga": (640, 480, 586.), "hd": (1280, 720, 1143.)}[mode]
    fx = f if fx is None else fx
    cam = dict(width=w, height=h, fx=fx, fy=fx if fy is None else fy,
               cx=(w-1)*.5 if cx is None else cx, cy=(h-1)*.5 if cy is None else cy,
               baseline_mm=baseline_mm, d_cx=d_cx)
    if (not np.isfinite(list(cam.values())).all() or min(cam["fx"], cam["fy"]) <= 0.
            or baseline_mm < 0. or not (0. <= cam["cx"] < w and 0. <= cam["cy"] < h)):
        raise ValueError("相机焦距、基线或主点不合法")
    return cam


def triangle(ground, vertical, angles):
    """Virtual camera positions in the rotating object's frame, not stereo baselines."""
    yaw = np.radians(angles)
    xyz = np.stack([ground*np.sin(yaw), np.full(3, vertical), -ground*np.cos(yaw)], axis=1)
    delta = [np.linalg.norm(xyz[i]-xyz[j]) for i, j in combinations(range(3), 2)]
    radius = np.hypot(ground, vertical)
    area = .5*np.linalg.norm(np.cross(xyz[1]-xyz[0], xyz[2]-xyz[0]))
    valid = ((np.all(yaw > 0.) or np.all(yaw < 0.)) and
             np.all(np.diff(np.abs(angles)) >= 15.))
    return {"chords_mm": np.asarray(delta), "central_angles_deg":
            2.*np.degrees(np.arcsin(np.clip(delta/(2.*radius), 0., 1.))),
            "area_mm2": float(area), "one_direction_gap15": bool(valid)}


def _faces(points, cam):
    """Eligibility only. A perfect interior mask says nothing about actual texture."""
    facing = lines.facing(points, cam)
    uv = lines.projection(points, cam)
    results, keys = [], set()
    for fixed in (2, 1):  # long, then short vertical walls
        visible = np.flatnonzero(facing[:, fixed])
        if not len(visible):
            results.append(dict(base_px=0., width_px=0., possible_patch=False, resolved=False))
            continue
        k = int(visible[0])*int(lines.BITS[fixed])
        end = k+int(lines.BITS[3-fixed])
        corner = [k, k+1, end+1, end]
        width, patch = width_and_support(cam, points[corner])
        base = np.linalg.norm(uv[:, k]-uv[:, end], axis=-1).min()
        height = np.linalg.norm(uv[:, [k, end]]-uv[:, [k+1, end+1]], axis=-1).min()
        resolved = bool(min(width, height) >= 12.)
        results.append(dict(base_px=float(base), width_px=float(width),
                            possible_patch=patch, resolved=resolved))
        if resolved:  # the contour solver's minimum resolved length
            keys.update(corner)
    return results, sorted(keys)


def _burst(cam, size, center, rotation, heading):
    angle = radians(heading)
    axes = np.array([[0., -1., 0.], [cos(angle), 0., sin(angle)],
                     [-sin(angle), 0., cos(angle)]]) @ rotation.T
    parts = (lines.COEFFICIENTS-.5)*size[[2, 0, 1]]
    points = center+parts@axes
    if points[:, 2].min() <= 0.:
        raise ValueError("有角点落在相机后方")
    uv = lines.projection(points, cam)
    margin = min(uv.min(), ([cam["width"]-1, cam["height"]-1]-uv).min())
    disp = uv[0, :, 0]-uv[1, :, 0]
    verdict = "ok"
    if margin < 0.:
        verdict = "clipped"
    elif disp.min() <= 0. or disp.max() >= 96.:
        verdict = "D96"
    faces, keys = _faces(points, cam) if verdict == "ok" else (None, [])
    if verdict == "ok" and not keys:
        verdict = "no_resolved_wall"
    info = dict(angle_deg=float(heading), margin_px=float(margin),
                q6_search_px=(float(disp.min()), float(disp.max())),
                faces=faces, corners=len(keys), status=verdict)
    # Derivatives of the projected 3D positions w.r.t. log L, W, H.
    dshape = (parts[keys, :, None]*axes[None, :, :])[:, [1, 2, 0], :]
    return info, (points[keys], dshape, center, axes[0])


def _jacobian(burst, cam, i, free):
    points, dshape, center, up = burst
    v = points-center
    # Shared unknown tilt/roll of support normal, independent headings and
    # one common or three free 3D translations. No tape or angle prior.
    columns = 3+(9 if free else 3)+2+3
    j = np.zeros((len(points), columns, 3))
    j[:, :3] = dshape
    t = 3+(3*i if free else 0)
    j[:, t:t+3] = np.eye(3)
    j[:, -5:-3] = np.cross(np.eye(3)[[0, 2]], v[:, None, :])
    j[:, -3+i] = np.cross(up, v)
    rows = []
    for eye in (0, 1):
        p = points-[eye*cam["baseline_mm"], 0., 0.]
        deriv = (j[:, :, :2]-j[:, :, 2:]*p[:, None, :2]/p[:, None, 2:])
        rows.append(deriv*[cam["fx"], cam["fy"]]/p[:, None, 2:])
    # left-u, left-v, right-u, right-v per distinct observed corner
    return np.concatenate(rows, axis=2).transpose(0, 2, 1).reshape(-1, columns)


def precision(bursts, cam, size, sigma=.25, offset=.20, *, free=False, slip=2.):
    """Radius of ideal single-axis 95% intervals and a common zero-point stress.

    This tests identifiability, never fits pixel depth or actual dimensions.
    """
    blocks = [_jacobian(b, cam, i, free) for i, b in enumerate(bursts)]
    all_rows = np.vstack(blocks)
    shape, pose = all_rows[:, :3], all_rows[:, 3:]
    q = shape - pose @ np.linalg.lstsq(pose, shape, rcond=1.e-11)[0]
    u, s, vt = np.linalg.svd(q, full_matrices=False)
    rank = int((s > max(1., s.max())*1.e-9).sum())
    if rank != 3:
        return dict(rank=rank)
    inv = (vt.T/s)@u.T
    radius = 1.96*sigma*np.linalg.norm(inv, axis=1)
    # A shared horizontal calibration error does not decrease with frames.
    delta = np.zeros(len(q))
    delta[2::4] = -offset
    result = dict(rank=rank, radius_pct=100.*radius, radius_mm=size*radius,
                  offset_pct=100.*(inv@delta))
    if not free:
        # First view sets the reference. Views 2 and 3 may slip in any
        # direction in the support plane. Worst signed displacement for
        # each individual dimension, not one simultaneous perturbation.
        up, lateral = bursts[0][-1], np.array([1., 0., 0.])
        ground = np.stack((lateral, np.cross(up, lateral)), axis=1)
        limits = np.cumsum([len(b) for b in blocks])
        perturb = np.zeros(3)
        for i in (1, 2):
            effect = inv[:, limits[i-1]:limits[i]] @ blocks[i][:, 3:6] @ ground
            perturb += slip*np.linalg.norm(effect, axis=1)
        result["pivot_pct"] = 100.*perturb
    return result

def plan(cam, size, ground, height=435., angles=(15., 40., 65.), pitch=None,
         sigma=.25, offset=.20, slip=2.):
    """Inputs are nominal quantities in mm, degrees and pixels for planning."""
    size = np.asarray(size, float)
    if (size.shape != (3,) or len(angles) != 3 or size[0] < size[1] or
            min(*size, ground, height, sigma) <= 0. or not 0. <= offset <= 2. or
            not np.isfinite([*size, *angles, ground, height, sigma, offset, slip]).all() or slip < 0. or
            max(abs(a) for a in angles) > 90.):
        raise ValueError("底长需不小于底宽，长度为正，偏角在 ±90° 内")
    vertical = height-size[2]*.5
    pitch = degrees(atan2(vertical, ground)) if pitch is None else pitch
    if not -90. < pitch < 90.:
        raise ValueError("检查俯角")
    p = radians(pitch)
    rotation = np.array([[1., 0., 0.], [0., cos(p), -sin(p)], [0., sin(p), cos(p)]])
    center = rotation @ [cam["baseline_mm"]*.5, vertical, ground]
    out = dict(pitch_deg=pitch, center_distance_mm=float(np.hypot(ground, vertical)),
               triangle=triangle(ground, vertical, angles), visits=[])
    bursts = []
    for angle in angles:
        result, burst = _burst(cam, size, center, rotation, angle)
        out["visits"].append(result)
        bursts.append(burst)
    if all(v["status"] == "ok" for v in out["visits"]):
        out["fixed"] = precision(bursts, cam, size, sigma, offset, slip=slip)
        out["free"] = precision(bursts, cam, size, sigma, offset, free=True)
    return out


def _nums(values):
    return " / ".join(f"{x:.2f}" for x in values)


def describe(cam, report, sigma, offset, slip):
    t = report["triangle"]
    print(f"{cam['width']}×{cam['height']}   fx {cam['fx']:.1f} px   实际双目基线假设 {cam['baseline_mm']:.1f} mm")
    print(f"俯角 {report['pitch_deg']:.1f}°，中心斜距 {report['center_distance_mm']:.0f} mm")
    print("假设原地旋转，等效视点弦长 mm（12 / 13 / 23）", _nums(t["chords_mm"]))
    print("绕箱体中心的视线夹角 °", _nums(t["central_angles_deg"]),
          " 等效视点三角形面积 mm²", round(t["area_mm2"]))
    if not t["one_direction_gap15"]:
        print("三次方向不一致或相邻角度差小于 15°，不符合当前采集计划。")
    for v in report["visits"]:
        print(f'{v["angle_deg"]:+.1f}°，边框余量 {v["margin_px"]:.1f} px，视差范围',
              _nums(v["q6_search_px"]), "px", v["status"])
        if v["faces"]:
            for label, f in zip(("宽面", "窄面"), v["faces"], strict=True):
                print(f'    {label}  底边投影 {f["base_px"]:.1f} px，净宽 {f["width_px"]:.1f} px，'
                      f'净宽与高度达到 12 px {"是" if f["resolved"] else "否"}，'
                      f'内区可能足够 {"是" if f["possible_patch"] else "否"}')
    if "fixed" not in report:
        print("存在裁切、超视差范围或无可用竖面，跳过三视角精度估算。")
        return
    print(f"假设每个角点每坐标独立噪声 σ={sigma:g} px。下列只是理想局部量级，未含材质或关联失败。")
    for key, label in (("fixed", "底中心不动"), ("free", "底中心各自未知")):
        r = report[key]
        if r["rank"] < 3:
            print(label, "独立长度维数", r["rank"], "，三边不可辨。")
            continue
        print(label, "长 / 宽 / 高 的理想 95% 半宽 mm", _nums(r["radius_mm"]),
              "相对 %", _nums(r["radius_pct"]))
        print(f"    共同视差零点 +{offset:g} px 的一阶变化 %", _nums(r["offset_pct"]))
        if "pivot_pct" in r:
            print(f"    后两次底中心各偏 {slip:g} mm 的分轴最坏一阶变化 %", _nums(r["pivot_pct"]))
    print("仅供采前选箱。没有测量图像，也没有确认真实精度。")


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--size", nargs=3, type=float, required=True, metavar=("L", "W", "H"))
    p.add_argument("--ground", type=float, required=True, help="镜头中点正下方到箱底中心，mm")
    p.add_argument("--height", type=float, default=435., help="镜头中心离放箱平面，mm")
    p.add_argument("--pitch", type=float, help="向下为正。省略时自动瞄准箱体中心")
    p.add_argument("--angles", nargs=3, type=float, default=[15., 40., 65.])
    p.add_argument("--mode", choices=("vga", "hd"), default="vga")
    for key in ("fx", "fy", "cx", "cy"):
        p.add_argument("--"+key, type=float)
    p.add_argument("--baseline", type=float, default=30.4)
    p.add_argument("--d-cx", type=float, default=0.)
    p.add_argument("--sigma", type=float, default=.25)
    p.add_argument("--offset", type=float, default=.2)
    p.add_argument("--slip", type=float, default=2.)
    a = p.parse_args()
    try:
        cam = camera(a.mode, fx=a.fx, fy=a.fy, cx=a.cx, cy=a.cy,
                     baseline_mm=a.baseline, d_cx=a.d_cx)
        report = plan(cam, a.size, a.ground, a.height, a.angles, a.pitch, a.sigma, a.offset, a.slip)
        describe(cam, report, a.sigma, a.offset, a.slip)
    except ValueError as error:
        p.error(str(error))


if __name__ == "__main__":
    main()
