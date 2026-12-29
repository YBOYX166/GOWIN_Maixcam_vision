"""One synthetic OSV8 optical control. No capture, file output or live station.

Without --run only render, inspect the optics and measure print repeatability.
With --run feed the same anonymous distorted gray arrays to the existing
offline replay. Score a frozen prediction once, including any refusal.
"""
from argparse import ArgumentParser
from contextlib import redirect_stdout
from hashlib import sha256
from itertools import islice
from time import monotonic, sleep
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import inspect_osv8 as intake
from inspect_osv8 import cv2, grid, need, np

sys.path[:0] = [str(HERE.parent / "material_set"), str(intake.reader.KIT / "same_rig")]
import radiance
import recipe
import rig_view


# Nominal one-metre construction in V20_CAPTURE_ENVELOPE. The metre is
# measured from the stereo midpoint to the carton centre, not along the floor.
DIMS = (300., 150., 180.)
RANGE = 1000.
LEVEL = 500.
HEADINGS = (32., 52., 72.)
ART = 20261229
NOISE = (812300, 812301, 812302, 812303)
SHAPE = (480, 640)
ZERO = np.zeros(3, float)
FLAGS = dict(synthetic_only=True, offline=True, real_capture=False, hardware_depth=False,
             station_verified=False, transport_verified=False, accepted=False,
             metric_authorized=False, identity_verified=False, accuracy_verified=False)


class Eye:
    """Native distorted pixel rays expressed in the rectified binocular frame."""
    def __init__(self, cal, index):
        need(index in (0, 1), "eye_index")
        self.k, self.d, self.r, self.p = (np.asarray(cal[key+str(index+1)], float)
                                         for key in "KDRP")
        self.c = -np.linalg.solve(self.p[:, :3], self.p[:, 3])

    def unit_z(self, pixels):
        # Only the rotation acts on a ray. The P translation is already in c.
        src = np.ascontiguousarray(pixels, dtype=float).reshape(-1, 1, 2)
        unit = cv2.undistortPointsIter(src, self.k, self.d, self.r, np.eye(3),
                                       (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS,
                                        20, 1.e-12)).reshape(-1, 2)
        need(np.isfinite(unit).all(), "invalid_sensor_ray")
        return unit

    def native(self, xyz):
        sensor = (np.asarray(xyz, float)-self.c) @ self.r
        need(np.all(sensor[:, 2] > 0.), "behind_raw_camera")
        return cv2.projectPoints(sensor, ZERO, ZERO, self.k, self.d)[0].reshape(-1, 2)


def layout(eyes):
    left, right = eyes
    need(np.allclose(left.c, 0.) and np.allclose(right.c[1:], 0.)
         and 27.5 <= right.c[0] <= 33., "wrong_eye_order")
    vertical = LEVEL - .5*DIMS[2]
    ahead = math.sqrt(RANGE**2 - vertical**2)
    rotation = recipe.rotation(math.atan2(vertical, ahead), 0.)
    common = dict(midpoint=((left.c+right.c)*.5).tolist(), elevation=LEVEL,
                  rotation=rotation.tolist(), back=ahead+1200., art=ART,
                  blur=[.68, .72], gain=[1., .985], noise=[1.25, 1.35])
    bodies = [None]
    for heading in HEADINGS:
        bodies.append(dict(center_local=[0., vertical, ahead],
                           axes_local=recipe.axes(math.radians(heading)).tolist(),
                           dims=list(DIMS), repeated=False))
    return common, tuple(bodies)


def corners(common, body):
    size = np.array(body["dims"])[[2, 0, 1]]
    local = body["center_local"] + (recipe.SIGN*size) @ np.asarray(body["axes_local"])
    return np.asarray(common["midpoint"]) + local @ np.asarray(common["rotation"]).T


def check_apertures(eyes, common, bodies):
    """Project all eight vertices, including occluded ones, into each raw sensor."""
    need(len(bodies) == 4 and bodies[0] is None, "scene_order")
    margin, largest = math.inf, 0.
    for body in bodies[1:]:
        xyz = corners(common, body)
        uv = []
        for eye in eyes:
            pixels = eye.native(xyz)
            clearance = np.minimum(pixels, [639., 479.]-pixels)
            margin = min(margin, float(clearance.min()))
            need(np.isfinite(pixels).all() and margin >= 3., "clipped_raw_corner")
            rays = np.column_stack((eye.unit_z(pixels), np.ones(8)))
            image = rays @ eye.p[:, :3].T
            recovered = image[:, :2] / image[:, 2:]
            expected = xyz @ eye.p[:, :3].T + eye.p[:, 3]
            delta = recovered - expected[:, :2]/expected[:, 2:]
            largest = max(largest, float(np.linalg.norm(delta, axis=1).max()))
            uv.append(recovered)
        need(largest < .01 and np.all(uv[0][:, 0] > uv[1][:, 0])
             and np.max(abs(uv[0][:, 1]-uv[1][:, 1])) < .02, "raw_rectified_projection")
    return dict(raw_corner_projections=48, min_border_px=round(margin, 3),
                max_round_trip_px=round(largest, 7))


def burst(common, body, eyes, seed, *, shape=SHAPE, samples=radiance.SAMPLES):
    # exposures() uses exactly one Layout and two clean sensor integrations.
    # Consume only the eight static pairs, never the three extra LIVE slots.
    stream = radiance.exposures(common, dict(object=body, noise_key=seed), eyes,
                                shape=shape, samples=samples)
    for pair in islice(stream, 8):
        yield pair.transpose(2, 0, 1)


def stationary(eye):
    """Same global and local motion limits as 06, one difference plane at a time."""
    n, h, w = eye.shape
    need(n == 8 and h % 6 == 0 and w % 8 == 0 and eye.dtype == np.uint8, "eight_gray_frames")
    first = eye[0].astype(np.int16)
    motion = patch = 0.
    for image in eye[1:]:
        diff = np.abs(image-first)
        motion = max(motion, float(diff.mean()))
        patch = max(patch, float(diff.reshape(6, h//6, 8, w//8).mean((1, 3)).max()))
    need(motion <= 2.5 and patch <= 10., "synthetic_motion")
    mean = np.rint(eye.mean(axis=0, dtype=np.float32)).astype(np.uint8)
    need(33 <= mean.mean() <= 225 and (mean >= 250).mean() <= .15, "synthetic_exposure")
    return mean, motion, patch


def render():
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    cal = grid._camera()
    grid.cp.validated_camera(cal)
    eyes = Eye(cal, 0), Eye(cal, 1)
    common, bodies = layout(eyes)
    audit = check_apertures(eyes, common, bodies)
    raw = np.empty(intake.reader.SHAPE, dtype=np.uint8)
    seen, quality = set(), []
    for g, (body, seed) in enumerate(zip(bodies, NOISE, strict=True)):
        for dst, pair in zip(raw[g], burst(common, body, eyes, seed), strict=True):
            dst[:] = pair
            seen.update(sha256(image).digest() for image in dst)
        left, ml, pl = stationary(raw[g, :, 0])
        right, mr, pr = stationary(raw[g, :, 1])
        # An image-level eye-order check independent of the analytic vertices.
        proof = rig_view.check(left, right, cal)
        need(proof["status"] == "OK", "synthetic_eye_order_or_rectification")
        quality.append((max(ml, mr), max(pl, pr), proof["positive_fraction"], proof["dy_p95_px"]))
    need(len(seen) == 64, "repeated_synthetic_exposure")
    motion, patch, positive, dy = zip(*quality)
    audit.update(pairs=32, distinct_eyes=len(seen), max_motion=round(max(motion), 4),
                 max_patch_motion=round(max(patch), 4), min_positive_fraction=round(min(positive), 4),
                 max_vertical_p95_px=round(max(dy), 4))
    raw.flags.writeable = False
    return raw, audit


def _freeze(raw, ctx):
    """Only the immutable raw planes and the existing model context cross this boundary."""
    before = sha256(raw).digest()
    with redirect_stdout(sys.stderr):
        record = intake.execute(raw, ctx)
    need(not raw.flags.writeable and sha256(raw).digest() == before, "synthetic_pixels_changed")
    need(len(record["traces"]) == 4 and record["binding_sha256"] == ctx.seal
         and all(v["frames"] == 8 and v["binding_sha256"] == ctx.seal
                 and v["depth_source"] == "E98_STOCK_VERILATOR"
                 and v["hardware_depth"] is v["transport_verified"] is v["accuracy_verified"] is False
                 for v in record["traces"]), "incomplete_synthetic_replay")
    # Freeze the COMPLETE prediction before constructing the scoring plan.
    return intake.dump(record)


def _compare(frozen):
    import score_dev
    record = json.loads(frozen)
    result = record["geometry"]
    need(intake.dump(record) == frozen and result["schema"] == "osv8_optical_candidates_v1"
         and result["simulated"] is result["offline"] is True and result["common"] is None
         and all(result[k] is False for k in ("board", "accepted", "metric_authorized",
                 "identity_verified", "accuracy_verified", "hardware_depth", "station_verified",
                 "transport_verified")), "non_synthetic_candidate")
    plan = dict(tier_mm=1000, dims_mm=list(DIMS), range_mm=RANGE)
    scores = score_dev.compare(result, plan)
    returned = result["candidate_common"] is not None
    need(returned or not scores["joint_pass"], "missing_candidate_cannot_pass")
    return dict(geometry=result, scores=scores,
                synthetic_joint=dict(total=1, returned=int(returned),
                                     passed=int(scores["joint_pass"]),
                                     failed=int(not scores["joint_pass"])))


class SerialReplay:
    """Allow a brief resource dip *between* groups. Never bypass a replay gate."""
    def __init__(self, source):
        self._source = source
        self.seal = source.seal
        self.cam = source.cam

    @staticmethod
    def idle_check():
        import psutil
        deadline = monotonic() + 180.
        while psutil.virtual_memory().available < 3600 * 1024**2:
            need(monotonic() < deadline, "postpone_low_memory")
            sleep(2.)
        intake.check_resources()

    def run(self, group):
        self.idle_check()
        result = self._source.run(group)
        # Let the next unmodified intake.check_resources() see a rested
        # machine even after the final burst. No failed exposure is retried.
        self.idle_check()
        return result


def main(argv=None):
    parser = ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--run", action="store_true", help="run the locked E98 CPU replay in memory")
    args = parser.parse_args(argv)
    if args.run:
        intake.check_resources()
    raw, optics = render()
    output = dict(FLAGS, schema="osv8_synthetic_walk_v1", optics=optics, replayed=args.run)
    if args.run:
        intake.check_resources()
        frozen = _freeze(raw, SerialReplay(grid.bind()))
        del raw
        output.update(_compare(frozen))
    else:
        report, rectified = intake.run_prints(raw)
        del rectified, raw
        output["prints"] = report
    return output


if __name__ == "__main__":
    print(intake.dump(main()).decode("ascii"))
