"""Offline border and scale diagnostics. Never changes Q6 or a solver input."""
import argparse
from target import where, read, text, write, require, fingerprint, room
from trial import verify
from render import PLAN, cv2, np, H, W, warp


def footprint(q4):
    valid = ((q4[..., 0] >= 0) & (q4[..., 0] < (W-1)*16) &
             (q4[..., 1] >= 0) & (q4[..., 1] < (H-1)*16))
    # Candidate centre plus a one-pixel disparity neighbour on either
    # side of an eleven-column ZNCC window requires 13 right columns.
    return [cv2.erode(valid[:, :, i].astype("u1"), np.ones((11,width), "u1"),
                      borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
            for i, width in enumerate((11,13))]


def policies(frame, windows):
    q = frame[..., 4].astype("i4") + frame[..., 5].astype("i4")*256
    flag = frame[..., 6]
    present = ((q > 0) & (q < 6144) & (flag & 2 != 0) & (flag & 16 == 0))
    refined = present & (flag & 128 != 0)
    y, x = np.mgrid[:H, :W]
    d = (q + 32) >> 6
    xr = x-d
    complete = (present & windows[0] & (xr >= 0) & (xr < W) &
                windows[1][y, xr.clip(0,W-1)])
    # This is a *diagnostic* interior-range test on the emitted disparity.
    # It does not infer the precise pre-refine SGM centre or re-label output.
    inrange = (d >= 1) & (d <= 94)
    return q/64., dict(native=present, refined=refined, aperture=complete,
                       aperture_mid=complete & inrange, refined_mid=refined & inrange)


def plane_metrics(fb, z, disp, mask):
    d = disp[mask]
    err = d - fb/z
    depth_delta = fb/d-z
    fail = mask & (np.abs(disp-fb/z)>1.)
    y,x = np.where(fail)
    return dict(used=int(d.size), coverage=float(d.size/(W*H)),
                mae_px=float(abs(err).mean()), bad1=int(fail.sum()),
                bounds_bad1=[int(v) for v in (x.min(), y.min(), x.max(), y.max())] if x.size else None,
                near_floor=int(np.count_nonzero(d >= 94.5)),
                z_bias_mm=float(np.median(depth_delta)),
                z_p95_mm=float(np.percentile(np.abs(depth_delta), 95)))


def derive(label):
    room()
    base, ref, _ = verify(label)
    result = read(base/"result.json")
    require(result["files"]["stream.bin"] == fingerprint(base/"stream.bin"), "stream changed")
    data = np.memmap(base/"stream.bin", mode="r", dtype="u1", shape=(11,H,W,7))
    windows = footprint(warp.expand(ref.grid))
    fb = ref.hardware["FB_MM_Q6"]/64.
    planes = {}
    # No support mask from truth. Each policy is chosen only from the
    # deployed grid, raw confidence flags and integer neighbourhood.
    for i, (tag, z) in enumerate(PLAN[:8]):
        d, cases = policies(data[i], windows)
        planes[f"{tag}_{z}"] = {k:plane_metrics(fb, z, d, m) for k,m in cases.items()}
    # Conservative absolute d errors for overestimating Z by 0.5%, 1%, 2%.
    limits = {str(z):{str(rel):float((fb/z)*rel/(1+rel)) for rel in (.005, .01, .02)}
              for z in (2000, 3000)}
    return dict(production=False, synthetic=True, plane_scores=planes, fb=fb,
                axial_disparity_budget_px=limits, result_sha256=fingerprint(base/"result.json"),
                source=fingerprint(core_path()))


def core_path():
    from pathlib import Path
    return Path(__file__).resolve()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    data = derive(args.name)
    if args.save:
        write(where(args.name)/"diagnostic.json", text(data))
    for key, p in data["plane_scores"].items():
        print(key, *(f"{k} {a['used']} {a['mae_px']:.5f} {a['bad1']} {a['z_p95_mm']:.2f}"
                     for k, a in p.items()))
    print(data["axial_disparity_budget_px"])
