"""Independent raw/rect/Q6 integrity, analytic plane and box diagnostics."""
import argparse
import re

from target import HERE, core, require, read, write, text, fingerprint, room
import trial
import mapping
import correction
from render import PLAN, W, H, SURFACES, HALF, cv2, np, warp, raw
import grid_budget


def rhythm(d):
    log = (d/"sim.log").read_text().splitlines()
    require(log[0].endswith("chunks=30 synthetic=1 calibrated=0") and
            log[-1] == "PASS optical 10 images + 1 dense repeat" and len(log) == 13, "run lines")
    results = []
    for i, line in enumerate(log[1:-1], 1):
        r = {k:int(v) for k, v in re.findall(r"(\w+)=(\d+)", line)}
        require(r["id"] == i and r["n"] == H*W and r["row"] == (1728 if i <= 10 else 1280)
                and 0 < r["first"] < r["last"] <= r["done"] <= r["commit"]
                and r["raw"] < 32768 and r["rect"] < 16384, "scoreboard")
        if i <= 10:
            # s_end is driven at zero-based t=749*1728. The sampled commit
            # after that rising edge is reported in one-based cycle numbers.
            require(r["commit"] == 1728*749+1, "late VSYNC")
        results.append(r)
    return dict(frame=results, raw_margin=32768-max(r["raw"] for r in results),
                rect_margin=16384-max(r["rect"] for r in results),
                paced_drain_margin=min(r["commit"]-r["done"] for r in results[:10]),
                frames_per_second=54.e6/(1728*750), dense_cycles=results[-1]["commit"])


def errors(v):
    a = np.abs(v)
    p95 = float(np.percentile(a, 95))
    return dict(mean=float(v.mean()), mae=float(a.mean()), abs_p95=p95, median=float(np.median(v)))


def optics(s, ideal, support, is_box):
    """Geometry only, before any access to estimated disparity."""
    sample = s[support]
    expected = ideal[support]
    result = dict(q4_dx=errors(sample[:, 2]-expected),
                  q4_dy=errors(sample[:, 3]))
    if not is_box:
        result.update(float_dx=errors(sample[:, 0]-expected),
                      float_dy=errors(sample[:, 1]),
                      q4_minus_float_dx=errors(sample[:, 2]-sample[:, 0]))
    return result


def measure(mask, usable, refined, d, ideal, z, fb):
    size = int(mask.sum())
    keep = mask & usable
    count = int(keep.sum())
    out = dict(pixels=size, usable=count, coverage=count/size if size else None,
               refined_count=int((keep & refined).sum()))
    if count:
        delta = d[keep]-ideal[keep]
        error = fb / d[keep]-z[keep]
        out.update(px=errors(delta), z_mm=errors(error),
                   z_mape_pct=100*float(np.abs(error/z[keep]).mean()),
                   over_1px=int((np.abs(delta)>1).sum()))
    return out


def box_masks(g, observe):
    labels = g["surfaces"]
    visible = (labels >= 0) & g["support"]
    samples = np.argwhere(visible)
    require(len(samples) > 4096 and len(np.unique(labels[visible])) == 3, "three visible surfaces")
    out = dict(dimensions_for_renderer_only_mm=[int(n) for n in 2*HALF],
               projected_bounds_xyxy=[int(v) for v in (*samples.min(axis=0)[::-1],
                                                        *samples.max(axis=0)[::-1])],
               visible=observe(visible), silhouette_pixels=int((labels >= 0).sum()),
               occluded=int(np.count_nonzero(g["occlusion"] & (labels>=0))))
    kernel = np.ones((13, 13), "u1")
    for j, side in enumerate(SURFACES):
        front = visible & (labels == j)
        inner = cv2.erode(front.astype("u1"), kernel).astype(bool)
        out[side] = dict(inner=observe(inner), edge=observe(front & ~inner))
    return out


def score(ref, q4, tables, tag, nominal, frame):
    # Seal the optional post-processing candidates before consulting any
    # ground truth. They may consume only the synthetic training calibration
    # and the native code. Coverage and truth enter evaluation below.
    q = frame[..., 4].astype("u2") | (frame[..., 5].astype("u2") << 8)
    eligible, proposals = correction.propose(tables, q)
    g = mapping.calibration(ref, q4, tag, nominal)
    box = tag == "carton"
    aperture = g["support"]
    fb = float(ref.hardware["FB_MM_Q6"]) / 64.
    z = g["depth"]
    ideal = fb/z
    result = dict(supported=int(aperture.sum()), fov_fraction=float(aperture.mean()),
                  max_inverse_residual_px=g["residual"],
                  geometric=optics(g["sample"], ideal, aperture, box))
    conf = frame[..., 6]
    require(np.all((q < 6144) | (q == 65535)), "out-of-range disparity")
    d = q.astype("f8") / 64.
    usable = (q != 0) & (q < 6144) & (conf & 2 != 0) & (conf & 16 == 0)
    refined = (conf & 128) != 0
    def observe(region):
        return measure(region, usable, refined, d, ideal, z, fb)
    result.update(on_support=observe(aperture),
                  no_support=observe(~aperture), all_pixels=observe(np.ones_like(aperture)),
                  raw_left_invalid_used=int((~g["left_valid"] & usable).sum()),
                  inverse_occlusions=int(g["occlusion"].sum()))
    shared = eligible & usable & aperture
    if box:
        shared &= g["surfaces"] >= 0
    require(int(shared.sum()) > 4096, "inadequate comparison coverage")
    result["sampling_comparison"] = {
        key: dict(shared=int(shared.sum()), px=errors(proposal[shared]-ideal[shared]),
                  z_mm=errors(fb/proposal[shared]-z[shared]))
        for key, proposal in proposals.items()}
    if box:
        result["carton"] = box_masks(g, observe)
    else:
        # Coverage, signed depth bias and disparity MAE in spatial tiles.
        # These use 8x4 fixed cells, independent of decoded values.
        rows = []
        for y0 in range(0, H, 180):
            cells = []
            for x0 in range(0, W, 160):
                roi = np.s_[y0:y0+180, x0:x0+160]
                ok = aperture[roi] & usable[roi]
                require(int(ok.sum())>0, "void tile")
                geom = g["sample"][roi][..., 2][ok] - ideal[roi][ok]
                disp = d[roi][ok]
                delta = disp - ideal[roi][ok]
                e = fb/disp-z[roi][ok]
                cells.append([int(ok.sum()), float(geom.mean()), float(delta.mean()),
                              float(abs(delta).mean()), float(np.median(e))])
            rows.append(cells)
        result["spatial_tiles"] = rows
        result["matcher_minus_geometry_px"] = errors((d-g["sample"][..., 2])[aperture & usable])
    return result, (d, aperture & usable)


def paired(data, fb):
    intersection = np.logical_and.reduce([valid for _, valid in data.values()])
    matched = data["matched"][0][intersection]
    base = data["fitted"][0][intersection]
    result = dict(common=int(intersection.sum()), fraction=float(intersection.mean()))
    for name, (v, _) in data.items():
        d = v[intersection]
        ref = matched if name in ("matched", "fitted") else base
        result[name] = dict(reference="matched" if ref is matched else "fitted",
                            delta_px=errors(d-ref), delta_mm=errors(fb/d-fb/ref))
    return result


def assess(label):
    available = room()
    folder, ref, setup = trial.verify(label)
    result = read(folder/"result.json")
    require(result["files"] == {k:fingerprint(folder/k) for k in ("sim.log","stream.bin","setup.json")},
            "integrity failure")
    require(setup["numpy"] == np.__version__ and setup["opencv"] == cv2.__version__,
            "runtime changed")
    require(mapping.checks(ref), "lens test")
    require((folder/"packets.bin").read_bytes() == b"".join(warp.datagrams(ref.grid, 1)), "grid bytes")
    budget = grid_budget.assess(ref.grid)
    maps = warp.expand(ref.grid)
    tables = correction.offsets(ref.optics, maps)
    data = np.memmap(folder/"stream.bin", mode="r", dtype="u1", shape=(11,H,W,7))
    pairs = np.memmap(folder/"pairs.bin", mode="r", dtype="u1", shape=(11,H,W,2))
    require(np.array_equal(data[-1], data[3]), "dense raster differs")
    summary = dict(calibration=ref.tag(), frame_budget=rhythm(folder), grid=budget,
                   synthetic=True, physical_fps=None, real_metric_accuracy=None, device=False,
                   result_sha256=fingerprint(folder/"result.json"),
                   scorer={p.name:fingerprint(p) for p in [HERE/"mapping.py", HERE/"score.py",
                           HERE/"correction.py",
                           core.HERE/"grid_budget.py"]},
                   tile_columns=["usable", "optical_dx_px", "q6_bias_px", "q6_mae_px", "z_median_mm"],
                   results={}, common={})
    valid = [mapping.valid(maps[:, :, i].astype("f8")/16.) for i in range(2)]
    require([int(a.sum()) for a in valid] == budget["valid_per_eye"] and
            int((valid[0] & valid[1]).sum()) == budget["jointly_valid"], "raster aperture")
    joined = {2000:{}, 3000:{}}
    for index, (tag, z) in enumerate(PLAN):
        frame = data[index]
        original = raw(ref, tag, z)
        require(setup["hashes"][index] == core.sha(original.tobytes()) and
                np.array_equal(original, pairs[index]) and np.array_equal(frame[:, :, :2], original),
                "raw pair or pixel address")
        for eye in (0, 1):
            target = warp.raster(original[..., eye], maps[:, :, eye])
            require(np.array_equal(target, frame[..., eye+2]), "rectified pixel mismatch")
        if index == 10:
            continue
        record, values = score(ref, maps, tables, tag, z, frame)
        summary["results"][f"{tag}_{z}"] = record
        if tag != "carton":
            joined[z][tag] = values
        active = record["carton"]["visible"] if tag == "carton" else record["on_support"]
        print(tag, z, "points", active["usable"], "MAE px", round(active["px"]["mae"],5),
              "Z median mm", round(active["z_mm"]["median"],3), flush=True)
    summary["common"] = {str(z):paired(values, ref.hardware["FB_MM_Q6"]/64.)
                          for z, values in joined.items()}
    summary["raw_values_exact"] = summary["rectified_values_exact"] = 11*2*H*W
    summary["dense_repeat_bytes_exact"] = H*W*7
    require(available > 2*1024*1024 and trial.verify(label)[2] == setup, "changed after scoring")
    return folder, summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    folder, data = assess(args.name)
    if args.save:
        write(folder/"measurement.json", text(data))
    if (folder/"measurement.json").is_file():
        require(data == read(folder/"measurement.json"), "different measurement")
    print("PASS", core.sha(text(data).encode()))
