"""Independent ray projection of analytic targets onto two distorted sensors."""
from dataclasses import dataclass

from target import require
import scenes
from scenes import cv2, np
from geometry_v11.v20.calibration import warp

cv2.setNumThreads(1)
W, H = 1280, 720
HALF = np.array([210., 175., 105.])
POSE = cv2.Rodrigues(np.deg2rad([18., 0., 0.]))[0] @ cv2.Rodrigues(np.deg2rad([0., 35., 0.]))[0]
TAGS = ("matched", "fitted", "drift_x", "drift_y", "carton")
PLAN = [(tag, z) for tag in TAGS for z in (2000, 3000)] + [("fitted", 3000)]
SURFACES = ("side", "top", "front")


@dataclass
class Eye:
    # A transforms camera vectors to the left rectified reference axes.
    k: np.ndarray
    d: np.ndarray
    a: np.ndarray
    c: np.ndarray

    def unit_z(self, uv):
        pts = np.ascontiguousarray(uv, dtype=np.float64)
        return cv2.undistortPoints(pts.reshape(-1, 1, 2), self.k, self.d,
                                   R=self.a).reshape(pts.shape)

    def point(self, uv, z):
        return self.unit_z(uv)*(np.asarray(z)-self.c[2])[..., None]+self.c[:2]

    def native(self, xy, z):
        xyz = np.empty((*xy.shape[:-1], 3), np.float64)
        xyz[..., :2], xyz[..., 2] = xy-self.c[:2], z-self.c[2]
        return cv2.projectPoints(xyz.reshape(-1, 3), self.a.T, np.zeros(3),
                                 self.k, self.d)[0].reshape(xy.shape)


def eyes(ref, tag):
    require(tag in TAGS, "unspecified scene")
    est = ref.optics
    left = np.array(est["R1"])
    if tag == "matched":
        # Counterfactual control. Make the two physical cameras match the
        # estimated parameters exactly. Preserve the quantised grid.
        k, d, r, t = [tuple(np.array(est[a+str(i)]) for i in (1, 2))
                      for a in ("K", "D")] + [np.array(est["R"]), np.ravel(est["T"])]
    else:
        k, d = (scenes.K1.copy(), scenes.K2.copy()), (scenes.D1, scenes.D2)
        r, t = scenes.ROT, scenes.T
        if tag in ("drift_x", "drift_y"):
            k[1][int(tag == "drift_y"), 2] += .20
    right = left @ r.T
    out = Eye(k[0], d[0], left, np.zeros(3)), Eye(k[1], d[1], right, -right @ t)
    if tag == "matched":
        require(np.linalg.norm(right-np.asarray(est["R2"])) < 1e-9 and
                np.linalg.norm(out[1].c-[est["baseline_mm"], 0., 0.]) < 1e-7,
                "nonparallel control")
    return out


def hit(eye, uv, z):
    """Local ray/slab intersection, including occlusion. Background at z+650."""
    direction = eye.unit_z(uv)
    ray = np.empty((*uv.shape[:-1], 3))
    ray[..., :2], ray[..., 2] = direction, 1.
    source = (eye.c - [0., 0., z]) @ POSE
    local = ray @ POSE
    with np.errstate(divide="ignore"):
        t0, t1 = (-HALF-source)/local, (HALF-source)/local
    start = np.minimum(t0, t1)
    near = start.max(axis=-1)
    valid = (near > 0) & (near < np.maximum(t0, t1).min(axis=-1))
    face = np.where(valid, np.argmax(start, axis=-1), -1).astype("i1")
    depth = np.where(valid, near + eye.c[2], z+650.)
    point = (depth-eye.c[2])[..., None] * ray + eye.c
    return face, point, source + local*(depth-eye.c[2])[..., None]


def print_field(x, y, phase=0.):
    """Continuous irradiance on a world surface, identical for both eyes."""
    a = x + 1.8*np.sin(.114*y+phase)
    b = y + 1.1*np.cos(.071*x-phase)
    return (127. + 34.*np.sin(.217*a+.321*b+phase) + 21.*np.cos(.829*a-.221*b)
            + 15.*np.sin(.141*a-.643*b) + 22.*np.cos(1.201*a+.969*b+phase)
            + 11.*np.cos(1.446*a-.711*b) + 7.*np.sin(1.831*a+.524*b))


def target(ref, tag, z, eye, index):
    # Integer sensor pixel centres, no rectification, no forward splatting.
    image = np.empty((H, W), "f")
    f = ref.hardware["FX_INT"]
    for y0 in range(0, H, 32):
        sl = slice(y0, min(H, y0+32))
        y, x = np.mgrid[sl, :W]
        uv = np.stack((x, y), -1)
        if tag != "carton":
            xy = eye.point(uv, z)
            image[sl] = print_field(xy[..., 0]*f/z, xy[..., 1]*f/z)
        else:
            shape, xyz, loc = hit(eye, uv, z)
            value = print_field(xyz[..., 0]*f/(z+650), xyz[..., 1]*f/(z+650))
            value = .60*value+17.
            for j in range(3):
                mask = shape == j
                a, b = loc[mask, (j+1)%3], loc[mask, (j+2)%3]
                value[mask] = print_field(a*.41, b*.41, .81*j)+[0., 12., 7.][j]
            image[sl] = value
    # Shared noise across paired controls, independent across cameras.
    # Model monochrome radiance after the lens and direct RGB565 quantisation.
    image = cv2.GaussianBlur(image, (5, 5), .68)
    noise = np.random.default_rng(209061+index+z).standard_normal(image.shape, dtype="f")
    gray = np.clip(np.rint(image + noise), 0, 255).astype("u2")
    red, green = gray >> 3, gray >> 2
    light = ((red*8+red//4)+(green*4+green//16))//2
    return light.astype("u1")


def raw(ref, tag, z):
    return np.stack([target(ref, tag, z, eye, i)
                     for i, eye in enumerate(eyes(ref, tag))], axis=2)


if __name__ == "__main__":
    from target import reference
    ref = reference()
    for tag in TAGS:
        a, b = eyes(ref, tag)
        uv = np.array([[16., 16.], [641., 359.], [1254., 701.]])
        for eye in (a, b):
            err = np.max(abs(eye.native(eye.point(uv, 3000.), 3000.)-uv))
            require(err < 1e-5, "ray/projection mismatch")
        print(tag, b.c, "PASS")
