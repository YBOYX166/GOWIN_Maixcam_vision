"""Radiance-only rendering of independently distorted native Y8 views.

No disparity, masks, outlines, poses or sampled depths leave the renderer.
The surface and sensor coordinates have different domains. Both eyes see
one printed material in millimetres, with independent optical projection.
"""
import cv2
import numpy as np

SAMPLES = ((-.25, -.25), (.25, -.25), (-.25, .25), (.25, .25))
TEXELS = 1.5
cv2.setNumThreads(1)


def _paper(code, repeated):
    rng = np.random.default_rng(code)
    if repeated:
        a = np.full((64, 96), 181, np.uint8)
        cv2.rectangle(a, (8, 8), (87, 55), 96, 4, cv2.LINE_AA)
        cv2.circle(a, (25, 30), 10, 60, -1, cv2.LINE_AA)
        cv2.line(a, (46, 20), (75, 20), 48, 6, cv2.LINE_AA)
        cv2.line(a, (46, 38), (66, 38), 65, 5, cv2.LINE_AA)
    else:
        a = np.full((784, 784), 181, np.uint8)
        # A fixed, metric layout. Neither dimensions nor sample labels are
        # encoded in the glyphs. A larger face exposes more of the same ink.
        for y in range(26, 766, 87):
            x = int(rng.integers(10, 40))
            while x < 760:
                tone = int(rng.integers(37, 97))
                width = int(rng.integers(38, 125))
                glyph = int(rng.integers(0, 4))
                if glyph == 0:
                    cv2.circle(a, (x+24, y+24), 18, tone, 5, cv2.LINE_AA)
                    cv2.line(a, (x, y+14), (x+40, y+14), tone, 6, cv2.LINE_AA)
                elif glyph == 1:
                    word = "".join(rng.choice(list("KQVPWTRFDNA"), size=3))
                    cv2.putText(a, word, (x, y+37), cv2.FONT_HERSHEY_DUPLEX,
                                1.05, tone, 3, cv2.LINE_AA)
                    width = 79
                elif glyph == 2:
                    for k in range(0, 36, 13):
                        end = x+int(rng.integers(25, width))
                        cv2.line(a, (x, y+k), (end, y+k), tone, 5, cv2.LINE_AA)
                else:
                    cv2.rectangle(a, (x, y), (x+width, y+41), tone, 4, cv2.LINE_AA)
                    for _ in range(4):
                        xx = x+int(rng.integers(8, width-8))
                        cv2.line(a, (xx, y+8), (xx, y+32), tone, 3)
                x += width+int(rng.integers(12, 38))
    grain = rng.normal(0., 3., a.shape).astype("f")
    return a.astype("f")+cv2.GaussianBlur(grain, (3, 3), .55)


def _backdrop(rng, mean, spread):
    a = np.full((512, 512), mean, np.float32)
    for scale, weight in ((24, .5), (96, .75), (256, .5)):
        noise = rng.normal(0., spread*weight, (scale, scale)).astype("f")
        a += cv2.resize(noise, a.shape, interpolation=cv2.INTER_CUBIC)
    return np.clip(a, 24., 230.)


def _paint(tile, u, v):
    # Each strip contains fewer than OpenCV's 32767 rows.
    uv = np.column_stack([u, v]).astype("f").reshape(-1, 1, 2)
    return cv2.remap(tile, uv, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP).ravel()


class Layout:
    def __init__(self, common, body):
        self.cal = common
        self.body = body
        self.rot = np.array(common["rotation"])
        self.mid = np.array(common["midpoint"])
        self.level = common["elevation"]
        self.wall = common["back"]
        rng = np.random.default_rng(common["art"])
        self.floor = _backdrop(rng, 139., 27.)
        self.paint = _backdrop(rng, 105., 18.)
        if body:
            self.C = np.array(body["center_local"])
            self.axes = np.array(body["axes_local"])
            self.half = .5*np.asarray(body["dims"])[[2, 0, 1]]
            self.paper = [_paper(common["art"]+a+1, body["repeated"]) for a in range(3)]

    def shade(self, origin, r):
        # The first forward hit can be a wall, floor or carton.
        plane = (self.level-origin[1])/np.maximum(r[:, 1], 1.e-9)
        back = (self.wall-origin[2])/np.maximum(r[:, 2], 1.e-9)
        floor = plane < back
        nearest = np.minimum(plane, back)
        p = origin+r*nearest[:, None]
        light = np.empty(len(r), np.float32)
        if np.any(~floor):
            x, y = p[~floor, :2].T
            light[~floor] = _paint(self.paint, x*.44, y*.42)
        if np.any(floor):
            x, z = p[floor, 0], p[floor, 2]
            base = _paint(self.floor, x*.68, z*.68)
            base -= 25.*((x+17.) % 425. < 3.)
            base -= 20.*(z % 580. < 2.)
            if self.body:
                local = (p[floor]-self.C)@self.axes[1:].T
                # Contact and a soft, slightly displaced directional shadow.
                clearance = np.maximum(abs(local)-self.half[1:], 0.)
                blur = np.maximum(abs(local-[-18., 21.])-self.half[1:], 0.)
                base *= (1.-.26*np.exp(-np.sum((clearance/9.)**2, axis=1))
                         -.22*np.exp(-np.sum((blur/31.)**2, axis=1)))
            light[floor] = base
        if not self.body:
            return light

        o = (origin-self.C)@self.axes.T
        direction = r@self.axes.T
        near_zero = abs(direction) < 1.e-11
        denom = np.where(near_zero, 1.e-11, direction)
        a, b = (-self.half-o)/denom, (self.half-o)/denom
        entry = np.minimum(a, b)
        hit = entry.max(axis=1)
        inside = (hit > 0.) & (hit < nearest) & (hit <= np.maximum(a, b).min(axis=1))
        dominant = entry.argmax(axis=1)
        for face in range(3):
            mask = inside & (dominant == face)
            if not np.any(mask):
                continue
            location = o+direction[mask]*hit[mask, None]
            if face == 0:
                u, v = location[:, 1]+self.half[1], location[:, 2]+self.half[2]
                width, high = 2.*self.half[1], 2.*self.half[2]
                gain = 1.12
            else:
                axis = 3-face
                u, v = location[:, axis]+self.half[axis], self.half[0]-location[:, 0]
                width, high = 2.*self.half[axis], 2.*self.half[0]
                gain = .71+.28*abs(self.axes[face, 2])
            ink = _paint(self.paper[face], TEXELS*u, TEXELS*v)
            edge = np.minimum.reduce([u, v, width-u, high-v])
            ink[edge < 3.] = 171.
            ink[edge < 1.] *= .80
            # The tape can obscure printing but carries no ground-truth marks.
            tape = abs((v if face == 0 else u)-.5*(high if face == 0 else width))
            ink += np.where(tape < 17., 13., 0.)+np.where(abs(tape-17.) < .75, 15., 0.)
            light[mask] = gain*ink
        return light

    def sensor(self, eye, index, *, shape=(720, 1280), samples=SAMPLES):
        height, width = shape
        origin = (np.asarray(eye.c)-self.mid)@self.rot
        field = np.empty(shape, np.float32)
        for y in range(0, height, 16):
            end = min(y+16, height)
            yy, xx = np.mgrid[y:end, :width]
            pixels = np.column_stack([xx.ravel(), yy.ravel()])
            tile = np.zeros(len(pixels), np.float32)
            for dx, dy in samples:
                xy = eye.unit_z(pixels+[dx, dy])
                rays = np.column_stack([xy, np.ones(len(xy))])@self.rot
                tile += self.shade(origin, rays)
            vignette = 1.-.15*((xx/width-.48)**2+(yy/height-.48)**2)
            light = (.98+.05*xx/width)*vignette*self.cal["gain"][index]
            field[y:end] = (tile.reshape(yy.shape)/len(samples))*light
        return cv2.GaussianBlur(field, (7, 7), self.cal["blur"][index])


def exposures(common, item, eyes, *, shape=(720, 1280), samples=SAMPLES):
    """Yield 8 static pairs + 3 fresh pairs in interleaved L/R unsigned bytes."""
    layout = Layout(common, item["object"])
    pair = [layout.sensor(eye, k, shape=shape, samples=samples) for k, eye in enumerate(eyes)]
    rng = np.random.default_rng(item["noise_key"])
    for _ in range(11):
        y8 = np.empty((*shape, 2), dtype=np.uint8)
        global_gain = 1.+rng.normal(0., .002)
        for k, clean in enumerate(pair):
            sigma = common["noise"][k]
            noise = rng.standard_normal(clean.shape, dtype=np.float32)
            noise *= sigma*np.sqrt(np.maximum(.4, clean/125.))
            y8[:, :, k] = np.rint(np.clip(clean*global_gain+noise, 0., 255.)).astype("u1")
        yield y8
