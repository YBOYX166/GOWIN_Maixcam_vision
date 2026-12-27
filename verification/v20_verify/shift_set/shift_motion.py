"""Synthetic generation and independent post-seal geometry tests. No image input."""
from secrets import randbits
from shift_reader import io, np, require, stamp
from render import eyes
from recipe import create

TIER = 2000
LIMIT = 2.
VERSION = "one_box_same_floor_v1"


def build(seed, lenses):
    # Draw a completely new matched scene. Reuse only the nonperiodic carton
    # branch. Neither another suite's files nor its seed enter this function.
    src = create(seed, TIER, lenses)
    group = next(k["group"] for k in src["groups"] if k["material"] == "A")
    items = src["slots"][4*group:4*group+4]
    c = src["common"]
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(731,)))
    rot, mid = np.asarray(c["rotation"]), np.asarray(c["midpoint"])
    # A natural forward/backward drift and a smaller unordered lateral slip.
    # Endpoints must not admit ANY common distance under the unchanged gate.
    axial = rng.choice([-1., 1.]) * np.array([-1., 0., 1.]) * rng.uniform(48., 56., 3)
    lateral = rng.uniform(-22., 22., 3)
    for i, entry in enumerate(items):
        entry["index"] = i
        body = entry["object"]
        if body is None:
            continue
        local = np.asarray(body["center_local"])
        offset = np.array([lateral[i], 0., axial[i]])
        xyz = mid + rot @ (local + offset)
        vertices = np.asarray(body["corners"]) + (rot @ offset)
        body.update(center_local=(local + offset).tolist(), xyz=xyz.tolist(),
                    corners=vertices.tolist(), rig_range_mm=float(np.linalg.norm(xyz-mid)),
                    range_mm=float(np.linalg.norm(xyz)), identity=0)
    return dict(kind=VERSION, seed=seed, tier=TIER, common=c, slots=items)


def commitments(plan):
    return [stamp(dict(scene=stamp(plan["common"]), kind=plan["kind"], entry=slot))
            for slot in plan["slots"]]


def check(plan, ref):
    """Verify the floor, both apertures and independent Euclidean ranges."""
    lenses = eyes(ref, "fitted")
    fields, entries = plan["common"], plan["slots"]
    require(plan["kind"] == VERSION and plan["tier"] == TIER and len(entries) == 4
            and entries[-1]["object"] is None and len({e["noise_key"] for e in entries}) == 4
            and [e["index"] for e in entries] == [0, 1, 2, 3], "missing_view_or_control")
    rot = np.array(fields["rotation"])
    mid = np.mean([a.c for a in lenses], axis=0)
    require(np.allclose(fields["midpoint"], mid, atol=1e-9, rtol=0.)
            and np.allclose(rot.T@rot, np.eye(3), atol=1.e-10)
            and np.linalg.det(rot) > 0., "instrument_moved")
    first = entries[0]["object"]
    centers, distances = [], []
    for entry in entries[:3]:
        b = entry["object"]
        require(b and b["dims"] == first["dims"] and not b["repeated"]
                and b["identity"] == first["identity"], "wrong_box")
        xyz = np.asarray(b["corners"])
        local = (xyz-mid) @ rot
        # Build axes from the eight corners, not as a side effect of rendering.
        dirs = local[[1, 2, 4]] - local[0]
        lens = np.linalg.norm(dirs, axis=1)
        floor = local[::2, 1]
        ctr = xyz.mean(0)
        radius = float(np.linalg.norm(ctr-mid))
        require(np.allclose(floor, fields["elevation"], atol=1e-7, rtol=0.)
                and np.all(local[1::2, 1] < floor)
                and np.allclose(lens[[1, 2, 0]], b["dims"], rtol=0., atol=1e-7)
                and np.allclose(dirs/lens[:, None], b["axes_local"], rtol=0., atol=1e-9)
                and np.allclose(local.mean(0), b["center_local"], atol=1.e-8, rtol=0.)
                and abs(np.prod(lens)*.001-b["volume_cm3"]) < 1.e-7
                and abs(radius-b["rig_range_mm"]) < 1.e-8
                and abs(np.linalg.norm(ctr)-b["range_mm"]) < 1.e-8, "invalid_floor_or_pose")
        # The nominal intrinsics are estimated. Keep the physical midpoint
        # for truth and the estimated stereo offset for all candidates.
        io.hd_probe.geometry(b, io.optics(ref))
        for eye in lenses:
            uv = eye.native(xyz[:, :2], xyz[:, 2])
            require(np.min(uv) > 3 and np.min([io.W, io.H]-uv) > 3, "native_clip")
            require(np.max(abs(eye.point(uv, xyz[:, 2])-xyz[:, :2])) < .03,
                    "native_inverse_projection")
        centers.append(local[::2].mean(0))
        distances.append(radius)
    drift = np.linalg.norm(np.diff(centers, axis=0), axis=1)
    require(np.min(drift) > 20. and np.max(drift) < 85.
            and min(distances)*(1.+LIMIT/100) < max(distances)*(1.-LIMIT/100),
            "weak_movement_control")
    return True


def fresh(ref):
    plan = build(randbits(128), eyes(ref, "fitted"))
    check(plan, ref)
    return plan
