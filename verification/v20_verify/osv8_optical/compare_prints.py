"""Paired, pixel-only synthetic controls for the two OSV8 print inspectors.

No capture path, model selection or output file. The only data read from
disk are the repository's pinned optical calibration and its binding.
"""
from argparse import ArgumentParser
from hashlib import sha256
import gc
import json
import math
import os
import sys

for _key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_key] = "1"

if __package__:
    from . import synthetic_walk as walk
    from . import affine_loops, prints
else:
    import synthetic_walk as walk
    import affine_loops, prints

cv, np, need = walk.cv2, walk.np, walk.need
radiance = walk.radiance
TIERS = (1000, 2000)
CASES = ("normal", "same_print_other_boxes", "unrelated_prints",
         "disjoint_printed_faces", "unprinted")
NEGATIVES = CASES[2:]
METHODS = ("native", "affine")


def _layout(eyes, tier, case):
    need(tier in TIERS and case in CASES, "unknown_synthetic_control")
    common, bodies = walk.layout(eyes)
    # V20_CAPTURE_ENVELOPE uses the same three angles but a larger box
    # and a higher tripod in the second set. Only the renderer sees them.
    if tier == 2000:
        vertical = 650. - .5*320.
        ahead = math.sqrt(tier**2-vertical**2)
        rotation = walk.recipe.rotation(math.atan2(vertical, ahead), 0.)
        common.update(rotation=rotation.tolist(), elevation=650., back=ahead+1200.)
        for body in bodies[1:]:
            body["center_local"] = [0., vertical, ahead]
            body["dims"] = [420., 210., 320.]
    if case == "same_print_other_boxes":
        # Three physically different supported boxes, cut from the same
        # printed stock. Vary both spans, retain the centre and elevation.
        for body, factors in zip(bodies[2:], ((1.10, 1.15), (.92, .88)), strict=True):
            size = body["dims"]
            body["dims"] = [size[0]*factors[0], size[1]*factors[1], size[2]]
    return common, bodies


class _Scene(radiance.Layout):
    """Keep the backdrop and lighting fixed while intervening on the object."""
    def __init__(self, common, body, case, visit):
        super().__init__(common, body)
        self.bare = ()
        if body is None:
            return
        if case == "unrelated_prints":
            # Changing common['art'] would also replace the floor and wall.
            self.paper = [radiance._paper(common["art"]+100*visit+k, False) for k in range(3)]
        elif case == "disjoint_printed_faces":
            # The long wall, short wall and lid use separate original art.
            # Only one is uncovered per stop, hence no common printed area.
            self.bare = tuple(k for k in range(3) if k != (2, 1, 0)[visit-1])
        elif case == "unprinted":
            self.bare = (0, 1, 2)

    def shade(self, origin, rays):
        field = super().shade(origin, rays)
        if not self.bare:
            return field
        # Filling a paper texture alone leaves the renderer's central tape
        # and edge ink. Remove those too, on covered faces only. The entire
        # supported prism is above the floor and in front of the back wall.
        o = (origin-self.C) @ self.axes.T
        d = rays @ self.axes.T
        d = np.where(abs(d) < 1.e-11, 1.e-11, d)
        a, b = (-self.half-o)/d, (self.half-o)/d
        entry = np.minimum(a, b)
        start = entry.max(axis=1)
        inside = (start > 0.) & (start <= np.maximum(a, b).min(axis=1))
        face = entry.argmax(axis=1)
        for k in self.bare:
            gain = 1.12 if k == 0 else .71+.28*abs(self.axes[k, 2])
            field[inside & (face == k)] = 181.*gain
        return field


def _exposures(scene, eyes, seed, *, shape=walk.SHAPE, samples=radiance.SAMPLES):
    """Same two sensor integrations and noise draws as radiance.exposures.

    That routine constructs its own plain Layout. Here the prebuilt Layout
    may contain a covered surface. Test parity on a sparse unmodified sensor.
    """
    pair = [scene.sensor(eye, k, shape=shape, samples=samples) for k, eye in enumerate(eyes)]
    rng = np.random.default_rng(seed)
    for _ in range(8):
        gain = 1.+rng.normal(0., .002)
        frame = np.empty((2, *shape), np.uint8)
        for k, clean in enumerate(pair):
            noise = rng.standard_normal(clean.shape, dtype=np.float32)
            noise *= scene.cal["noise"][k]*np.sqrt(np.maximum(.4, clean/125.))
            frame[k] = np.rint(np.clip(clean*gain+noise, 0., 255.)).astype("u1")
        yield frame


def _render(cal, eyes, tier, case):
    """Generate one four-stop set. No collection or scoring interface."""
    cv.setRNGSeed(0)
    common, bodies = _layout(eyes, tier, case)
    walk.check_apertures(eyes, common, bodies)
    raw = np.empty(walk.intake.reader.SHAPE, np.uint8)
    seen = set()
    for g, (body, seed) in enumerate(zip(bodies, walk.NOISE, strict=True)):
        if body is None or case in ("normal", "same_print_other_boxes"):
            stream = walk.burst(common, body, eyes, seed)
        else:
            stream = _exposures(_Scene(common, body, case, g), eyes, seed)
        for dst, source in zip(raw[g], stream, strict=True):
            dst[:] = source
            seen.update(sha256(image).digest() for image in dst)
        del stream, source
        left, _, _ = walk.stationary(raw[g, :, 0])
        right, _, _ = walk.stationary(raw[g, :, 1])
        proof = walk.rig_view.check(left, right, cal)
        need(proof["status"] == "OK", "synthetic_eye_order_or_rectification")
    need(len(seen) == 64, "repeated_synthetic_exposure")
    raw.flags.writeable = False
    return raw


def _summarize(report):
    """Retain every attempted direct pair and its original refusal reason."""
    need(report["scope"] == "local_print_only" and report["advisory_only"] is True
         and all(report[key] is False for key in
                 ("metric_authorized", "accuracy_verified", "identity_verified")),
         "non_advisory_print_report")
    pairs = report["pairs"]
    need([tuple(r["stops"]) for r in pairs] == list(prints.PAIRS)
         and all(type(r["supported"]) is bool for r in pairs), "invalid_pair_order")
    n = sum(r["supported"] for r in pairs)
    cycle = report["cycle"]["state"]
    need(report["supported_pairs"] == n and
         (cycle in ("consistent", "inconsistent", "no_shared_area", "unstable_transfer")
          if n == 3 else cycle == "not_tested"), "invalid_cycle")
    return dict(supported_pairs=n, cycle=cycle, reasons=[r["reason"] for r in pairs],
                supported=[r["supported"] for r in pairs])


def _compare(rectified, valid):
    """The image arrays alone cross each inspector boundary, in the same order."""
    def fingerprint():
        need(not rectified.flags.writeable and not valid.flags.writeable, "writable_pixels")
        return sha256(rectified).digest(), sha256(valid).digest()

    before = fingerprint()
    output = {}
    for name, inspect in (("native", prints.inspect_prints),
                          ("affine", affine_loops.inspect_affine)):
        cv.setRNGSeed(0)
        output[name] = _summarize(inspect(rectified, valid))
        need(fingerprint() == before, "inspector_changed_pixels")
    a, b = (output[k]["supported"] for k in METHODS)
    output["affine_only"] = sum(y and not x for x, y in zip(a, b, strict=True))
    output["native_only"] = sum(x and not y for x, y in zip(a, b, strict=True))
    return output


def _one(cal, eyes, tier, case):
    raw = _render(cal, eyes, tier, case)
    # Same deterministic, in-memory Q4 remap as synthetic_walk. No executable.
    rectified, valid = walk.intake.reader.corrected(raw)
    del raw
    result = _compare(rectified, valid)
    del rectified, valid
    return dict(tier_mm=tier, case=case, **result)


def _totals(rows):
    result = dict(sets=len(rows), attempted_pairs=3*len(rows),
                  affine_only=sum(r["affine_only"] for r in rows),
                  native_only=sum(r["native_only"] for r in rows))
    for method in METHODS:
        result[method] = dict(supported_pairs=sum(r[method]["supported_pairs"] for r in rows),
                              consistent_cycles=sum(r[method]["cycle"] == "consistent" for r in rows))
    return result


def main(argv=None):
    ArgumentParser(description=__doc__, allow_abbrev=False).parse_args(argv)
    cv.setNumThreads(1)
    cv.ocl.setUseOpenCL(False)
    cal = walk.grid._camera()
    walk.grid.cp.validated_camera(cal)
    eyes = tuple(walk.Eye(cal, i) for i in range(2))
    rows = []
    for tier in TIERS:
        for case in CASES:
            rows.append(_one(cal, eyes, tier, case))
            gc.collect()
            print(tier, case, "native/affine",
                  *(rows[-1][k]["supported_pairs"] for k in METHODS),
                  file=sys.stderr, flush=True)
    # A copied print on a different carton can be a TRUE print match. Keep
    # that identity counterexample out of the no-common-print denominator.
    return dict(walk.FLAGS, schema="osv8_synthetic_print_comparison_v1",
                advisory_only=True, model_replayed=False, discovery_frames=4,
                challenge_frames=4, pair_order=[list(pair) for pair in prints.PAIRS],
                normal=_totals([r for r in rows if r["case"] == "normal"]),
                identity_counterexamples=_totals([r for r in rows if r["case"] == CASES[1]]),
                no_common_print=_totals([r for r in rows if r["case"] in NEGATIVES]),
                results=rows)


if __name__ == "__main__":
    print(json.dumps(main(), sort_keys=True, separators=(",", ":"), allow_nan=False))
