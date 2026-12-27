"""Independent withheld poses and exact cross-implementation warp32 tests."""
import argparse
from hashlib import sha256
import json
import sys

import scenes
from scenes import cv2, np, obs, ROOT
from geometry_v11.v20.calibration import review, storage, warp

sys.path.insert(0, str(ROOT/"verification/sim_python"))
sys.path.insert(0, str(ROOT/"verification/v20_verify/core"))
import calib_and_lut as stock
import grid_budget


def detected(image):
    ok, points = cv2.findChessboardCornersSB(image, (9, 6), flags=cv2.CALIB_CB_NORMALIZE_IMAGE)
    obs.need(ok, "rendered_held_board")
    return obs._detect(image, obs.canonical(points))


def main(run, seal):
    cv2.setNumThreads(1)
    receipt = review.evaluate(run, seal, simulated=True)
    result = json.loads(receipt.body)
    record = result["candidate"]
    print("review_sha256", receipt.digest, flush=True)
    print("training", record["optics"]["rms"], "camera", result["camera"])
    print("warp", record["warp"])
    print("held", result["validation"])
    budget = grid_budget.assess(receipt.grid)
    expected = record["warp"]
    obs.need(budget["fits_warp32_nodes"] and budget["projected_raw_margin"] > 0 and
             budget["projected_tail_margin"] > 0 and
             all(budget[k] == expected[k] for k in ("jointly_valid", "lookback",
                 "lookahead", "required_remap_rows", "node_range_q4")), "independent_grid_budget")
    print("budget", budget)
    maps = warp.expand(receipt.grid)
    grid, _ = warp.parse(receipt.grid)
    for eye in (0, 1):
        x, y = stock.lut_grid_to_pixel_coords_q4(grid[:, :, eye], 1280, 720)
        np.testing.assert_array_equal(x, maps[:, :, eye, 0])
        np.testing.assert_array_equal(y, maps[:, :, eye, 1])
        del x, y
    # Re-render the held exposures from independent optical truth only
    # after freezing the camera. No rendered frame or calibration image saved.
    held = []
    for i in obs.HELD:
        frame = next(scenes.raw_arrays(i))
        pts = []
        for eye, key in enumerate(("raw_left", "raw_right")):
            raw = frame[key]
            assigned = warp.raster(raw, maps[:, :, eye])
            prior = stock.remap_from_compressed_lut_fixed(raw, grid[:, :, eye])
            np.testing.assert_array_equal(prior, assigned)
            pts.append(detected(assigned))
        delta = abs(pts[0][:, 1]-pts[1][:, 1])
        held.extend(delta)
    photometric = float(np.percentile(held, 95))
    obs.need(photometric <= .5, "rendered_vertical_residual")
    rot = np.asarray(record["optics"]["R"]) @ scenes.ROT.T
    truth = dict(rotation_error_deg=float(np.degrees(np.linalg.norm(cv2.Rodrigues(rot)[0]))),
        translation_error_mm=float(np.linalg.norm(np.ravel(record["optics"]["T"]) - scenes.T)),
        baseline_error_pct=float(100.*abs(result["camera"]["baseline_mm"]/np.linalg.norm(scenes.T)-1.)))
    print("actual pixel detector", photometric, "known synthetic errors", truth)
    body = obs.json_bytes(dict(review=receipt.digest, independent_budget=budget, truth=truth,
        dense_coordinates=1280*720*4, rendered_values=1280*720*8, unequal=0,
        held_rendered_vertical_p95_px=photometric, board=False, production=False,
        sources={p.name: sha256(p.read_bytes()).hexdigest() for p in
                 (scenes.Path(grid_budget.__file__), scenes.Path(stock.__file__), scenes.Path(__file__))}))
    with (storage.folder(run)/"comparison.json").open("xb") as output:
        output.write(body)
    print("comparison_sha256", sha256(body).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("seal")
    main(**vars(parser.parse_args()))
