"""Independent analytic checks for the synthetic fractional-disparity planes.

No captured image or labels are read by this module. FP disparity errors
apply only to emitted, confidence-approved points. Always report coverage.
"""
import numpy as np

from run import require

W, H = 1280, 720
FB = 1172 * 30.4  # nominal fixture, px mm
SLOPE = .00095
RANGES = [500, 1000, 2000, 3000]
SCENARIOS = {1: "matched", 2: "gain_noise", 3: "gain_noise_dy0.20", 5: "matched_repeat"}


def stats(q, keep, truth):
    require(q.shape == keep.shape and q.shape[1] == truth.size, "ROI")
    truth = np.broadcast_to(truth, q.shape)
    q = q.astype(np.float64)/64
    signed = (q-truth)[keep]
    absolute = np.abs(signed)
    passed = int(keep.sum())
    metrics = dict(total=q.size, usable=passed, coverage=passed/q.size)
    if passed > 0:
        metrics.update(mae_px=float(absolute.mean()), bias_px=float(signed.mean()),
                       p95_px=float(np.percentile(absolute, 95)),
                       z_mape_pct=100*float(np.mean(absolute/q[keep])),
                       z_median_bias_mm=float(np.median(FB/q[keep]-FB/truth[keep])),
                       p_under_0p1=float(np.mean(absolute < .1)),
                       integer_mae_px=float(np.abs(np.rint(truth[keep])-truth[keep]).mean()))
    return metrics


def assess(q, trusted, seq, refined=None):
    typed = q.reshape(H, W)
    good = trusted.reshape(H, W)
    detail = None if refined is None else refined.reshape(H, W)
    # Mirror the Q4 warp's once-rounded vertical interpolation. Do not score
    # the 30-pixel bands at transitions between unrelated physical surfaces.
    sy = (176+16*np.arange(H)-np.arange(H)//2)/16.
    ranges = {}
    for j, distance in enumerate(RANGES):
        rows = (sy >= 180*j+30) & (sy < 180*j+150)
        columns = {}
        for label, start, stop in (("textured", 144, 928), ("flat", 992, 1248)):
            ideal = FB/distance + SLOPE*(np.arange(start, stop)-640.)
            m = stats(typed[rows, start:stop], good[rows, start:stop], ideal)
            # A gross sanity gate only. The reported quality must be read
            # alongside trusted count and the control with flat surfaces.
            if label == "textured":
                require(m["coverage"] > .60 and m["mae_px"] < 1,
                        f"bad plane at {distance} mm {SCENARIOS[seq]} {m}")
            columns[label] = m
            if detail is not None:
                full = good[rows, start:stop]
                flag = detail[rows, start:stop]
                columns[label+"_refined"] = stats(typed[rows, start:stop], full & flag, ideal)
                columns[label+"_coarse"] = stats(typed[rows, start:stop], full & ~flag, ideal)
                require(columns[label+"_refined"]["usable"]+columns[label+"_coarse"]["usable"]
                        == m["usable"], "confidence partition")
        ranges[str(distance)] = columns
    return dict(case=SCENARIOS[seq], ranges=ranges)


if __name__ == "__main__":
    x = np.arange(W, dtype=float)
    grid = np.round((11+np.arange(H)*31/32)*16+.01)/16
    row = np.asarray(RANGES)[(grid//180).astype(int)]
    reference = FB/row[:, None] + (x-640)*SLOPE
    codes = np.round(64*reference).astype("<u2")
    usable = np.ones((H, W), dtype=bool)
    usable[:, 960:] = False
    baseline = assess(codes, usable, 1)
    for record in baseline["ranges"].values():
        assert record["textured"]["mae_px"] < 1/128
        assert record["textured"]["coverage"] == 1
        assert record["flat"]["coverage"] == 0
        assert "mae_px" not in record["flat"]
    for bad in (np.zeros_like(codes), np.full_like(codes, 8192)):
        try:
            assess(bad, usable & (bad > 0) & (bad < 6144), 1)
        except RuntimeError:
            continue
        raise RuntimeError("invalid codes accepted")
    print("PASS fractional plane truth, Q6 rounding and rejection")
