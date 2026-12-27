"""Optical controls for HD cross-pose tests. No board data or saved pixels.

An opaque, nonperiodic print is projected on a visible face. Visibility
and Q6 confidence are recalculated from independent rays through both eyes.
The optional partial condition simulates absent depth on adjacent surfaces.
"""
from unittest.mock import patch
import hd_scene as sim
from hd_scene import Scene, cv2, np

ORIGINAL = sim.render
ARTWORK = 123


def _render(scene, cam, eye, ink):
    gray, z = ORIGINAL(scene, cam, eye)
    if ink is None:
        return gray, z
    center, axes, _ = sim.placement(scene)
    dims = np.asarray(sim.DIMS[scene.form])
    obj = np.array([[-1, -1, 1], [1, -1, 1], [1, -1, -1], [-1, -1, -1]]) * dims * .5
    pts = center + obj @ axes - [eye * cam["baseline_mm"], 0, 0]
    uv = (pts[:, :2] / pts[:, 2:] * [cam["fx"], cam["fy"]] +
          [cam["cx"] - eye * cam["d_cx"], cam["cy"]])
    rng = np.random.default_rng(ink)
    code = rng.choice(np.float32([-76., -22., 42., 80.]), (18, 27))
    stamp = cv2.resize(code, (270, 180), interpolation=cv2.INTER_NEAREST)
    stamp[:10, :] = stamp[-10:, :] = 0.
    stamp[:, :10] = stamp[:, -10:] = 0.
    transform = cv2.getPerspectiveTransform(np.float32([[0, 0], [269, 0], [269, 179], [0, 179]]),
                                            np.float32(uv))
    delta = cv2.warpPerspective(stamp, transform, gray.shape[::-1])
    return gray + cv2.GaussianBlur(delta, (7, 7), .88), z


def _unmatched(scene, cam, z):
    """Invalidate only simulated object facets with no reliable stereo return."""
    center, axes, _ = sim.placement(scene)
    half = np.asarray(sim.DIMS[scene.form]) * .5
    y, x = np.indices(z.shape, dtype="f")
    x = (x - cam["cx"]) * z / cam["fx"]
    y = (y - cam["cy"]) * z / cam["fy"]
    local = (np.dstack((x, y, z)) - center) @ axes.T
    hit = np.all(abs(local) <= half + .005, 2)
    front = abs(local[..., 1] + half[1]) <= .005
    return hit & ~front


def prepare(scene, cam, ink, partial):
    reject = None

    def render(scene, cam, eye):
        nonlocal reject
        image, z = _render(scene, cam, eye, ink)
        if partial and not eye:
            reject = _unmatched(scene, cam, z)
        return image, z

    # The original HD scene generator is unchanged. Patch only the
    # sensor renderer during this synchronous, single-process simulation.
    with patch.object(sim, "render", render):
        items = []
        for shot in sim.frames(scene, cam):
            if reject is not None:
                shot = shot.copy()
                shot["disp_q"][reject] = 0
                shot["conf"][reject] = 0
                shot.flags.writeable = False
            items.append(shot)
        return tuple(items)


def protocol():
    for i, (d, a) in enumerate(((1150, -35.), (1600, 41.))):
        yield "enroll", Scene(d, a, "weak", "pilot", 34091+i), ARTWORK, False
    for lost in (False, True):
        for i, (d, a) in enumerate(((2300, 19.), (3000, -17.), (1200, 1.))):
            yield "query", Scene(d, a, "weak", "pilot", 44451+i), ARTWORK, lost
    yield "different_print", Scene(2300, 19., "weak", "pilot", 50501), 926, False
    yield "weak_print", Scene(2300, 19., "weak", "pilot", 50502), None, False
    yield "empty", Scene(2300, 19., "empty", "empty", 50503), None, False


def data():
    for role, scene, art, partial in protocol():
        cam = sim.camera("hd_crop")
        yield role == "enroll", prepare(scene, cam, art, partial), cam
