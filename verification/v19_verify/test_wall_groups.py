"""In-memory geometry only. No measured dimensions or recordings are loaded."""
from types import SimpleNamespace
import unittest

from dev_roll import np, cv2
from geometry_v11 import panels
from geometry_v11.v19 import discover_planes as walls
from geometry_v11.optics import native
from udp_contest_v9 import DTYPE
from test_auto_v19 import Scene, sample
import wall_groups as experiment


class ScenePoints:
    """Project analytic planes onto distinct VGA sample cells and quantize Q6."""

    def __init__(self):
        self.cam = dict(fx=600., fy=600., cx=320., cy=240., baseline_mm=30., d_cx=0.)
        self.parts = []

    def fold(self, u=320, z=700., rotation=45., one=False, step=0):
        angle = np.deg2rad(rotation)
        a, b = np.cos(angle), np.sin(angle)
        origin = panels.rays(np.array([[u, 240]]), self.cam)[0]*z
        for side, normal in [(-1, [b, 0, a]), (1, [-a, 0, b])]:
            if one and side > 0:
                continue
            cells = np.array([(u+side*(4+8*i), 204+j*8+(step if side>0 else 0))
                              for i in range(8) for j in range(14)])
            q = 18000*(panels.rays(cells, self.cam)@normal)/(origin@normal)
            self.parts.append((cells, q))

    def slab(self, z=2300., x=60, y=320, weak=True):
        # A real ten-cell candidate can lose one 1/4 px sample to the
        # stricter reassignment residual, leaving fewer than ten cells.
        cells = np.array([(x+8*(i+2*(j%2)), y+j*8) for j in range(5) for i in range(2)])
        q = np.full(10, 18000./z)
        if weak:
            q[5] += .25
        self.parts.append((cells, q))

    def build(self, half_bad=False):
        uv, d = [np.concatenate(p) for p in zip(*self.parts, strict=True)]
        assert len(np.unique(uv//8, axis=0)) == len(uv)
        rays = panels.rays(uv, self.cam)
        d = np.rint(d*64.)/64.
        y, x = uv[:,1], uv[:,0]
        ev = SimpleNamespace(pairs=np.zeros((3,480,640), bool), med=np.zeros((3,480,640), "u2"))
        ev.pairs[:, y, x] = True
        ev.med[:, y, x] = np.rint(d*64.).astype("u2")
        if half_bad:
            ev.med[2, y, x] += 32
        ids, n = [], 0
        for cell, _ in self.parts:
            group = np.arange(n, n+len(cell))
            ids.append((group, walls.confirm(group, uv, rays, d, ev, self.cam)))
            n += len(cell)
        return uv, rays, d, ids, ev, self.cam


class Groups(unittest.TestCase):
    def test_front_and_single(self):
        p = ScenePoints()
        p.fold(rotation=0., one=True)
        with self.assertRaisesRegex(ValueError, "unresolved_uprights"):
            experiment.assign(*p.build())
        p.slab(weak=False)
        with self.assertRaisesRegex(ValueError, "unresolved_uprights"):
            experiment.assign(*p.build())

    def test_adjacent_and_nonadjacent(self):
        p = ScenePoints()
        p.fold()
        case = p.build()
        pair = experiment.assign(*case)
        self.assertFalse(pair.remote)
        self.assertLess(abs(pair.faces[0].normal@pair.faces[1].normal), .14)
        p = ScenePoints()
        p.fold(step=40)
        with self.assertRaisesRegex(ValueError, "unresolved_uprights"):
            experiment.assign(*p.build())

    def test_separate_background(self):
        for angle, z in ((30., 1700.), (45., 2300.), (55., 3100.)):
            with self.subTest(angle=angle, z=z):
                p = ScenePoints()
                p.fold(rotation=angle)
                base = experiment.assign(*p.build())
                p.slab(z)
                uv, rays, d, hy, ev, cam = p.build()
                with self.assertRaisesRegex(ValueError, "unsupported_secondary"):
                    walls.partition(hy, uv, rays, d, ev, cam)
                for ordered in (hy, list(reversed(hy))):
                    selected = experiment.assign(uv, rays, d, ordered, ev, cam)
                    self.assertEqual(len(selected.remote), 1)
                    self.assertEqual(len(selected.remote[0]), 10)
                    for face in selected.faces:
                        self.assertTrue(any(np.array_equal(face.xyz, old.xyz)
                                            for old in base.faces))

    def test_front_layer(self):
        p = ScenePoints()
        p.fold()
        p.slab(z=520.)
        with self.assertRaisesRegex(ValueError, "unseparated_depth"):
            experiment.assign(*p.build())

    def test_both_eyes(self):
        p = ScenePoints()
        target = panels.rays(np.array([[320,240]]), p.cam)*600.
        remote = panels.rays(np.array([[276,240]]), p.cam)*2000.
        with self.assertRaisesRegex(ValueError, "overlapping_context"):
            experiment.apart(target, remote, p.cam)

    def test_contacting_noise(self):
        p = ScenePoints()
        p.fold()
        p.slab(x=388, y=244)
        with self.assertRaisesRegex(ValueError, "unsupported_secondary"):
            experiment.assign(*p.build())

    def test_competition(self):
        p = ScenePoints()
        p.fold(u=184)
        p.fold(u=448, z=975.)
        p.slab(x=44)
        case = p.build()
        options = experiment.combinations_with_chart([w for _, w in case[3]], p.cam)
        self.assertEqual({ij for ij, _ in options}, {(0, 1), (2, 3)})
        with self.assertRaisesRegex(ValueError, "unresolved_uprights"):
            experiment.assign(*case)

    def test_temporal_conflict(self):
        p = ScenePoints()
        p.fold()
        with self.assertRaisesRegex(ValueError, "unstable_wall"):
            p.build(half_bad=True)


def synthetic(scene, z_back=None, *, occluder=False, half_shift=False):
    """Place two supported fragments of one distant sheet outside the hull."""
    eye_l, eye_r, d = scene.render()
    jitter = np.zeros_like(d, dtype=bool)
    if z_back is not None:
        disparity = scene.cam["fx"]*scene.cam["baseline_mm"]/z_back
        # Texture of the same physical sheet, projected separately in each eye.
        for eye, plane in enumerate((eye_l, eye_r)):
            x0 = int(32 - eye*disparity)
            yy, xx = np.mgrid[8:432,x0:x0+80]
            plane[yy,xx] = 51.+9.*np.sin((xx+eye*disparity)*.46)*np.cos(yy*.21)
        d[48:144,40:104] = disparity
        # Native loss only, no artificial joining of the two fragments.
        for j in range(5):
            for i in range(2):
                x, y = 40+8*(i+2*(j%2)), 320+8*j
                d[y:y+8,x:x+8] = disparity
                if (i, j) == (1, 2):
                    jitter[y:y+8,x:x+8] = True
    frames = []
    for k in range(8):
        rendered = (eye_l, eye_r, d)
        row = np.frombuffer(sample(rendered, k), DTYPE).reshape(d.shape).copy()
        if z_back is not None:
            # The far wall's noisy fragment falls inside the first gate only.
            remote = (d>0.) & (np.arange(640)<112) & (row["conf"]>0)
            row["disp_q"][remote] = round(disparity*64.)
            row["disp_q"][remote & jitter] += 16
        if half_shift and k>=4:
            # Same image edges, but a coherent change of measured range.
            changed = (row["disp_q"]<6144) & (np.arange(640)>=112)
            row["disp_q"][changed] += 10
        if occluder:
            # An opaque nearer object with a corresponding binocular edge.
            for eye, name in enumerate(("left", "right")):
                x = 296-eye*30
                pattern = np.where(np.arange(52)%8>=4, 232, 21)
                row[name][205:275,x:x+52] = pattern
                row["raw_"+name][205:275,x:x+52] = pattern
            row["disp_q"][205:275,296:348] = 30*64
            row["conf"][205:275,296:348] = 194
        row.flags.writeable = False
        frames.append(row)
    return tuple(frames)


class SyntheticVGA(unittest.TestCase):
    def setUp(self):
        self.scene = Scene()

    def test_baseline_and_remote_panels(self):
        for z in (None, 1750., 2300., 2950.):
            with self.subTest(background=z):
                frames = synthetic(self.scene, z)
                cam = self.scene.cam
                ev = native.Evidence(frames)
                old_failed = False
                try:
                    original = walls.find(ev, cam, frames)
                except ValueError as exc:
                    self.assertEqual(str(exc), "unsupported_secondary")
                    old_failed = True
                else:
                    self.assertEqual(original[-1]["source"], "walls_only")
                    del original
                del ev
                new = experiment.inspect_synthetic(frames, cam)
                self.assertEqual(new["remote"], int(old_failed))
                self.assertGreaterEqual(new["half_checks"], 2)
                self.assertGreater(new["flat_gain_px"], 2./64.)
                self.assertGreater(new["witnessed"], 0)
                self.assertFalse(new["published"])
                self.assertTrue(all(not f.flags.writeable for f in frames))
                if z is None:
                    self.assertFalse(old_failed)
                if z in (2300., 2950.):
                    self.assertTrue(old_failed)
                del frames

    def test_foreground_secondary(self):
        frames = synthetic(self.scene, 810.)
        with self.assertRaisesRegex(ValueError, "unseparated_depth"):
            experiment.inspect_synthetic(frames, self.scene.cam)

    def test_occluded(self):
        frames = synthetic(self.scene, 2300., occluder=True)
        with self.assertRaisesRegex(ValueError, "occluding_layer"):
            experiment.inspect_synthetic(frames, self.scene.cam)

    def test_conflicting_half_not_hidden(self):
        frames = synthetic(self.scene, 2300., half_shift=True)
        with self.assertRaisesRegex(ValueError, "temporal_surface_conflict"):
            experiment.inspect_synthetic(frames, self.scene.cam)

    def test_replayed_eye(self):
        frames = synthetic(self.scene)
        with self.assertRaisesRegex(ValueError, "repeated_eye"):
            experiment.inspect_synthetic((frames[1],) + frames[1:], self.scene.cam)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    unittest.main()
