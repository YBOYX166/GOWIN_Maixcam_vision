"""Generator/scorer only. A single predeclared relative lift for every quartet.

Re-use the sealed synthetic exposure schedule, never the old pixels or disparity.
The new camera aim depends on mount height and nominal tier alone. The simulator
repositions each box along the floor to hold its own stereo-centre range fixed.
No proposal, visibility score or previous pass/fail result selects a trial.
"""
from copy import deepcopy
from math import asin, atan2, degrees, sqrt
from pathlib import Path
import sys

BASE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(BASE / "shift_set"), str(BASE / "material_set")]
import shift_reader
from shift_reader import io, np, stamp
import recipe
import shift_motion
from render import eyes


DELTA_MM = 500.0
# Frozen A receipts in constrained/predict.py. Do not import a predictor here.
_SOURCE = {
    "shift_walk": (2000, "73ab71443440643fe181b8a982e03205b951cb5247ac7fce28cd087685a10025"),
    "material_mid": (2000, "2dcd4dabc9f78191a848255eb506a2115505d587f59158707428a37219545194"),
    "material_ready": (3000, "6495c31d150ed7c5f7d73fc1dac3a9038d131adcdfd67eb5e8069f0ddb819472"),
}
KEYS = tuple(_SOURCE)


def _need(value, reason):
    if not value:
        raise ValueError(reason)


def _rebuild(plan, ref):
    """Bind every field, including empty slots and replacements, to the seed."""
    seed, tier = plan["seed"], plan["tier"]
    _need(type(seed) is int and seed >= 0 and type(tier) is int
          and tier in (2000, 3000), "unsupported_schedule")
    optics = eyes(ref, "fitted")
    if plan["kind"] == shift_motion.VERSION:
        expected = shift_motion.build(seed, optics)
    else:
        expected = recipe.create(seed, tier, optics)
    _need(io.text(expected) == io.text(plan), "schedule_not_original")


def _sealed(key, ref):
    """Check A's schedule and metadata commitments without replaying A.

    Receipt -> start -> schedule and receipt -> slots -> data.json are pinned.
    The original read-only stream verifier remains responsible for A's binaries.
    """
    tier, receipt_sha = _SOURCE[key]
    shifted = key == "shift_walk"
    if shifted:
        root, _, locked, start = shift_reader.validate(key)
        group, secret = 0, root / "truth" / "sealed.json"
    else:
        root = io.root(key)
        _, locked, start = io.validate(root)
        group, secret = None, root / "custody" / "plan.json"
    path, indices = io.scope(root, group)
    _need(io.digest(path) == receipt_sha and ref.tag() == locked.tag()
          and stamp(ref.optics) == stamp(locked.optics), "wrong_receipt_or_lenses")
    doc = io.read(path)
    initial = io.digest(root / "start.json")
    _need(doc["initial"] == initial and doc["kind"] == io.KIND and doc["group"] == group
          and len(doc["slots"]) == len(set(doc["slots"])) == len(indices)
          and start["synthetic"] is True and start["physical"] is start["blind"] is False
          and start["numpy"] == np.__version__ and start["opencv"] == io.cv2.__version__
          and stamp(start) == initial, "changed_schedule_binding")
    if shifted:
        _need(doc["suite"] == key and doc["shift"] == shift_reader.KIND, "wrong_shift_suite")
    seen = set()
    for i, token in zip(indices, doc["slots"], strict=True):
        item = io.location(root, i)
        _need(io.digest(item / "seal.json") == token, "wrong_slot_seal")
        seal = io.read(item / "seal.json")
        data = io.read(item / "data.json")
        _need(seal["initial"] == data["initial"] == initial and data["index"] == i
              and seal["files"]["data.json"] == stamp(data)
              and seal["files"]["pairs.bin"] == data["binary"], "wrong_slot_metadata")
        ids = {token for pair in data["eyes"] for token in pair}
        _need(len(data["eyes"]) == io.N and all(len(p) == 2 for p in data["eyes"])
              and len(ids) == 2*io.N and not ids.intersection(seen), "unpaired_exposure")
        seen.update(ids)
        if shifted:
            shift_reader.check_commitment(i, start, data)
    _need(io.digest(secret) == start["schedule_commit"], "unbound_schedule")
    plan = io.read(secret)
    _need(stamp(plan) == start["schedule_commit"] and plan["tier"] == tier
          and (plan["kind"] == shift_motion.VERSION) == shifted, "wrong_synthetic_plan")
    _rebuild(plan, ref)
    if shifted:
        _need(shift_motion.commitments(plan) == start["commitments"], "unbound_shift_slots")
        shift_motion.check(plan, ref)
    _need(io.digest(path) == receipt_sha and io.digest(root / "start.json") == initial,
          "changed_during_validation")
    return plan


def original(key, ref):
    """Only the three committed public synthetic A schedules are addressable."""
    _need(type(key) is str and key in KEYS, "unknown_source")
    try:
        return _sealed(key, ref)
    except (KeyError, TypeError, RuntimeError, OSError, AttributeError, io.cv2.error) as exc:
        raise ValueError("original_binding_failed") from exc


def _optical_checks(plan, ref, raised):
    """Bounds are invariants of the entire generation envelope, never a filter.

    All angles below are degrees. No pose may be silently dropped or resampled.
    """
    c = plan["common"]
    rot = np.asarray(c["rotation"])
    mid = np.asarray(c["midpoint"])
    pitch = atan2(rot[2, 1], rot[2, 2])
    roll = atan2(rot[1, 0], rot[0, 0])
    optics = eyes(ref, "fitted")
    lo, hi = (12., 28.) if raised else (2., 12.)
    _need(lo < degrees(pitch) < hi and abs(degrees(roll)) <= 1.000001
          and np.allclose(rot, recipe.rotation(pitch, roll), atol=1.e-10, rtol=0.)
          and np.allclose(mid, np.mean([e.c for e in optics], axis=0), atol=1.e-9, rtol=0.),
          "different_mount")
    camera = io.optics(ref)
    for i, slot in enumerate(plan["slots"]):
        box = slot["object"]
        _need(i == slot["index"] and (box is None) == (i % 4 == 3), "different_sequence")
        if box is None:
            continue
        xyz = np.asarray(box["corners"])
        local = (xyz-mid) @ rot
        center = local.mean(0)
        sides = np.asarray(box["dims"])[[2, 0, 1]]
        basis = recipe.axes(np.deg2rad(box["yaw_deg"]))
        edges = local[[1, 2, 4]] - local[0]
        _need(np.max(abs(local[::2, 1]-c["elevation"])) < 1.e-7
              and np.max(abs(edges-sides[:, None]*basis)) < 1.e-7
              and np.max(abs(center-box["center_local"])) < 1.e-7
              and np.max(abs(xyz.mean(0)-box["xyz"])) < 1.e-7
              and abs(np.linalg.norm(center)-box["rig_range_mm"]) < 1.e-7
              and abs(np.linalg.norm(xyz.mean(0))-box["range_mm"]) < 1.e-7,
              "changed_contact_or_scale")
        io.hd_probe.geometry(box, camera)  # Rectified D96 and two full apertures.
        for eye in optics:
            uv = eye.native(xyz[:, :2], xyz[:, 2])
            _need(uv.min() > 3. and np.min([io.W, io.H]-uv) > 3.
                  and np.max(abs(eye.point(uv, xyz[:, 2])-xyz[:, :2])) < .03,
                  "native_projection")
            origin = (eye.c-mid) @ rot
            outward = (origin-center) @ basis.T
            rays = local[1::2]-origin
            angles = np.degrees(np.arctan2(rays[:, 1], np.hypot(rays[:, 0], rays[:, 2])))
            low, high = (8., 30.) if raised else (0., 10.)
            _need(outward[0] > .5*sides[0] and (abs(outward[1:]) > .5*sides[1:]).all()
                  and np.min(angles) > low and np.max(angles) < high,
                  "outside_physical_view_envelope")
    if plan["kind"] == shift_motion.VERSION:
        # The original test has no absolute height limit. Keep the same 20..85
        # mm slip and the incompatible fixed-range negative control in B.
        shift_motion.check(plan, ref)


def transform(plan, ref):
    """Return an independent B schedule with one mount for the entire suite."""
    try:
        _rebuild(plan, ref)
        _optical_checks(plan, ref, False)
        out = deepcopy(plan)
        common = out["common"]
        h, tier = common["elevation"], plan["tier"]
        delta = asin((h+DELTA_MM)/tier) - asin(h/tier)
        # Preserve the camera's roll, pitch perturbation and stereo offset.
        rotation = np.asarray(common["rotation"]) @ recipe.rotation(delta, 0.)
        common.update(elevation=h+DELTA_MM, rotation=rotation.tolist())
        mid = np.asarray(common["midpoint"])
        for slot in out["slots"]:
            obj = slot["object"]
            if obj is None:
                continue
            x, y, z = obj["center_local"]
            # Keep x and Euclidean range for this *particular* stop. The floor
            # marker must move towards the rig, never lock all stops to tier.
            dz2 = z*z - DELTA_MM*(2.*y+DELTA_MM)
            _need(dz2 > 0., "impossible_fixed_range")
            center = np.array([x, y+DELTA_MM, sqrt(dz2)])
            xyz = mid + rotation @ center
            extent = np.asarray(obj["dims"])[[2, 0, 1]]
            offsets = (recipe.SIGN*extent) @ np.asarray(obj["axes_local"])
            obj.update(center_local=center.tolist(), xyz=xyz.tolist(),
                       range_mm=float(np.linalg.norm(xyz)), corners=(xyz+offsets @ rotation.T).tolist())
        _optical_checks(out, ref, True)
        return out
    except (KeyError, TypeError, IndexError, RuntimeError, AttributeError, io.cv2.error) as exc:
        raise ValueError("invalid_synthetic_lift") from exc
