"""Independent pixel-domain check. Generated 720p frames only, no image files."""
import argparse
from unittest.mock import patch

from range_checks import SYNTHETIC, audit, check, cv2, np, warp
import scenes
from scenes import obs


def detect(image):
    # Only locate the dark board's extent on the uniform synthetic background.
    # Ignore any black support border. Subpixel estimates always use native 720p.
    x, y, w, h = cv2.boundingRect(cv2.inRange(image[40:-40, 40:-40], 0, 80))
    check(0 < w < 600 and 0 < h < 500, "synthetic_board_extent")
    x0, y0 = max(0, x+8), max(0, y+8)
    area = image[y0:y+h+72, x0:x+w+72]
    ok, raw = cv2.findChessboardCornersSB(area, obs.BOARD, flags=cv2.CALIB_CB_NORMALIZE_IMAGE)
    check(ok, "board_not_detected")
    seeds = obs.canonical(raw + [x0, y0])
    return obs._detect(image, seeds)


def render(slot, eye, offset, grid):
    # Replace one optical parameter only inside this synthetic renderer call.
    # The calibration used for predictions never sees this perturbed model.
    camera = scenes.K2.copy()
    camera[0, 2] += offset
    with patch.object(scenes, "K2", camera):
        image = scenes.render(slot, eye)
    noise = np.random.default_rng(52010+2*slot+eye)
    image += 1.6 * noise.standard_normal(image.shape, dtype=np.float32)
    grey = np.clip(np.rint(image), 0, 255).astype("u1")
    mapped = warp.raster(grey, grid)
    return detect(grey), detect(mapped)


def summarize(card, cal, grid, data):
    points = np.asarray(data)
    report = audit.analyze(card, points[:, :, 0], cal, grid, corners=True)
    measured = points[:, 0, 1] - points[:, 1, 1]
    poses = [entry["corner_columns"] for entry in report["per_pose"]]
    pred = np.array([entry["expected_d_px"] for entry in poses])
    pulled = np.array([entry["q4_d_px"] for entry in poses])
    error = measured[..., 0]-pred
    return dict(pose_medians=np.median(error, axis=1).tolist(),
                pixel_d_error=audit._stats(error),
                pixel_dy=audit._stats(measured[..., 1]),
                pixel_minus_pullback=audit._stats(measured[..., 0]-pulled),
                pullback_status=report["status"],
                budget_px=report["sensitivity"]["negative_d_budget_px"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic-review", nargs=2, default=SYNTHETIC,
                        metavar=("RUN", "REVIEW_SHA256"), help="use the scenes.py synthetic setup")
    args = parser.parse_args()
    card, _, cal, grid = audit.sealed_inputs(*args.synthetic_review, simulated=True)
    check(card == scenes.CARD, "different_board")
    maps = warp.expand(grid)
    reference, moved = [], []
    for slot in obs.HELD:
        left = render(slot, 0, 0., maps[:, :, 0])
        reference.append((left, render(slot, 1, 0., maps[:, :, 1])))
        moved.append((left, render(slot, 1, .20, maps[:, :, 1])))
    control = summarize(card, cal, grid, reference)
    shift = summarize(card, cal, grid, moved)
    print("nominal", control)
    print("right_cx_plus_020", shift)
    budget = control["budget_px"]
    check(max(abs(e) for e in control["pose_medians"]) < budget, "control_horizontal")
    check(max(shift["pose_medians"]) < -budget, "missing_pixel_shift")
    check(shift["pixel_dy"]["p95_abs"] < .40, "vertical_confounded")
    try:
        import psutil
        memory = psutil.Process().memory_info()
        if hasattr(memory, "peak_wset"):
            peak = memory.peak_wset / 2**20
            print(f"peak working set {peak:.2f} MiB")
            check(peak < 350., "memory_limit")
    except ImportError:
        print("peak working set not available")
    print("PASS one synthetic exposure per pose; no hardware, no measured field depth")


if __name__ == "__main__":
    main()
