"""Independent local sufficiency checks at one already measured Q6 position.

No image patch sweep, right-eye depth map, model, expected disparity or pixel
selection enters this module.  A positive vote never overrides a geometry veto.
"""
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
from zlib import crc32

import numpy as np

from .. import wire


# Independent causes can overlap. A mixed 11x11 halo is reported separately
# because the compact photometric witness only occupies a 5x5 centre.
UNSTABLE, BORDER, HIDDEN, MIXED, CLIPPED, DISAGREE, APERTURE, HALO = (1 << k for k in range(8))
NAMES = {"unstable": UNSTABLE, "border": BORDER, "hidden": HIDDEN, "mixed": MIXED,
         "clipped": CLIPPED, "disagree": DISAGREE, "aperture": APERTURE, "halo": HALO}
TAU = 24  # Temporal agreement in native Q6 codes, same as the existing wall check.
HD = (wire.HEIGHT, wire.WIDTH)


def _require(ok, msg):
    if not ok:
        raise ValueError(msg)


def _seal(a):
    return np.frombuffer(a.tobytes(), a.dtype).reshape(a.shape)


@dataclass(frozen=True, repr=False)
class Frozen:
    reference: np.ndarray
    flags: np.ndarray

    def fingerprint(self):
        h = sha256()
        h.update(self.reference)
        h.update(self.flags)
        return h.hexdigest()

    def observe(self, q, conf):
        """Replay one LIVE payload. Caller binds the session and motion state.

        The only spatial evidence is the previously frozen map. Reject full
        confidence to detect accidental use of extra STILL fields.
        """
        _require(isinstance(q, np.ndarray) and isinstance(conf, np.ndarray)
                 and q.shape == conf.shape == self.reference.shape == self.flags.shape
                 and q.dtype == np.uint16 and conf.dtype == np.uint8
                 and not np.any(conf & (255 ^ wire.CONF_LIVE)), "live_q6_flags_only")
        old = wire.reliable(q, conf)
        repeated = old & ((self.flags & UNSTABLE) == 0) & (
            abs(q.astype(np.int32) - self.reference) <= TAU)
        local = repeated & ((self.flags & (BORDER | HIDDEN | MIXED)) == 0)
        light = repeated & ((self.flags & (BORDER | CLIPPED | DISAGREE | APERTURE)) == 0)
        screen = local & light
        return {"old": old, "bit7": old & ((conf & 128) != 0), "repeat": repeated,
                "local": local, "light": light, "screen": screen,
                "full": screen & ((self.flags & HALO) == 0)}


def _anchor(frames):
    h, w = frames[0].shape
    ref = np.zeros((h, w), np.uint16)
    for row in range(0, h, 48):
        s = slice(row, row + 48)
        q = np.stack([f["disp_q"][s] for f in frames])
        conf = np.stack([f["conf"][s] for f in frames])
        valid = wire.reliable(q, conf)
        codes = np.where(valid, q, np.uint16(65535))
        codes.sort(axis=0)
        observed = np.take_along_axis(codes, valid.sum(0, keepdims=True) // 2, 0)[0]
        agree = valid & (abs(q.astype(np.int32) - observed) <= TAU)
        good = ((agree.sum(0) >= 5) & (agree[:4].sum(0) >= 2) & (agree[4:].sum(0) >= 2))
        ref[s] = np.where(good, observed, np.uint16(0))
    return ref


def _support(ref):
    """Visibility through right-pixel competition and local depth discontinuity."""
    h, w = ref.shape
    flags = (ref == 0).astype(np.uint8) * UNSTABLE
    x = np.arange(w, dtype=np.int32)
    for row in range(0, h, 48):
        s = slice(row, row+48)
        q = ref[s]
        right = x - ((q + 32) >> 6)
        border = (right < 3) | (x >= w-3)
        flags[s][border] |= BORDER
        # Right bins contain the foremost supported left return. No right
        # image reads and no second disparity candidate are used here.
        z = np.zeros_like(q)
        r = np.arange(len(q))[:, None]
        col = np.clip(right, 0, w-1)
        np.maximum.at(z, (r, col), q)
        flags[s][z[r, col] > q+64] |= HIDDEN
    flags[:2] |= BORDER
    flags[-2:] |= BORDER
    # Probe local continuity at the centre and flag a potentially contaminated
    # ZNCC footprint separately. A flat but wrong plane can evade both.
    padded = np.pad(ref, 5)
    for radius, bit, limit in ((2, MIXED, 48), (5, HALO, 64)):
        yes = np.zeros_like(ref, np.uint8)
        far = np.zeros_like(yes)
        step = 1 if radius == 2 else 5
        for dy in range(-radius, radius+1, step):
            for dx in range(-radius, radius+1, step):
                other = padded[5+dy:5+dy+h, 5+dx:5+dx+w]
                close = np.abs(other.astype(np.int16) - ref.view(np.int16)) <= limit
                yes += (other > 0) & close
                far += (other > 0) & ~close
        flags[(yes < (13 if radius == 2 else 5)) | (far >= (4 if radius == 2 else 2))] |= bit
    return flags


def _light(frames):
    """Independent half-burst averages. No raw or formatted preview pixels."""
    out = []
    for field in ("left", "right"):
        halves = np.zeros((2, *frames[0].shape), np.float32)
        for i, f in enumerate(frames):
            halves[i // 4] += f[field]
        out.append(halves.reshape(2, -1)*.25)
    return out


def _mean(a):
    return a.mean(axis=(-2, -1))


def _information(a, noise2):
    """Horizontal information after eliminating offset, gain and vertical motion.

    3x3 central differences inside the independent 5x5 patch. An ideally
    slanted line has a vertical ambiguity even at perfect photometric agreement.
    """
    dx = .5*(a[:, 1:4, 2:] - a[:, 1:4, :3])
    dy = .5*(a[:, 2:, 1:4] - a[:, :3, 1:4])
    light = a[:, 1:4, 1:4]

    def center(t):
        v = t.reshape(len(t), 9)
        return v - v.mean(1, keepdims=True)

    def dot(x, y):
        return np.einsum("ij,ij->i", x, y)

    x, y, z = center(dx), center(dy), center(light)
    inv = 1. / (dot(z, z) + 1.e-6)
    x = x - (dot(z, x)*inv)[:, None]*z
    y = y - (dot(z, y)*inv)[:, None]*z
    # Conditional information bound. 0.25 px vertical uncertainty is a
    # design sensitivity test, not an estimate of physical calibration.
    return dot(x, x) - dot(x, y)**2 / (dot(y, y) + noise2 / .25**2)


def _test(a, b):
    """Two radiometric tests and a local horizontal observability check."""
    bad = _mean((a < 5.) | (a > 250.) | (b < 5.) | (b > 250.)).max(0) > .12
    left = a - _mean(a)[..., None, None]
    right = b - _mean(b)[..., None, None]
    energy = _mean(left*left)
    other = _mean(right*right)
    cross = _mean(left*right)
    ratio = np.minimum(energy, other) / np.maximum(1.e-6, np.maximum(energy, other))
    match = (cross > .8*np.sqrt(energy*other)) & (ratio >= .16)
    # Estimated difference variance of the two temporal means, with a
    # radiometric floor for quantization and inter-camera imperfections.
    noise2 = 1.5**2 + .25*_mean((a[0]-a[1])**2 + (b[0]-b[1])**2)
    info = np.minimum(_information(a.mean(0), noise2), _information(b.mean(0), noise2))
    insufficient = info*.25**2 < noise2
    flags = bad.astype(np.uint8) * CLIPPED
    flags[~match.all(0)] |= DISAGREE
    flags[insufficient] |= APERTURE
    return flags


def _assess(frames):
    ref = _anchor(frames)
    flags = _support(ref)
    eyes = _light(frames)
    w = ref.shape[1]
    j = np.arange(-2, 3, dtype=np.int32)
    offset = j[:, None]*w + j
    # Another candidate is never evaluated. Split only the exact fractional
    # offset between the eyes so that their linear aperture blur is identical.
    indexes = np.flatnonzero((flags & (UNSTABLE | BORDER)) == 0).astype(np.int32)
    for i in range(0, len(indexes), 4096):
        loc = indexes[i:i+4096, None, None]
        q = ref.ravel()[loc].astype(np.int32)
        k = (q + 32) >> 6
        frac = q - (k << 6)
        t = abs(frac).astype(np.float32) / 128.
        sign = np.sign(frac)
        l = loc + offset
        r = l - k
        # Exact projected offset (l + frac/128) - (r - frac/128) = q/64.
        a = eyes[0][:, l]*(1.-t) + eyes[0][:, l+sign]*t
        b = eyes[1][:, r]*(1.-t) + eyes[1][:, r-sign]*t
        flags.ravel()[loc.ravel()] |= _test(a, b)
    return Frozen(_seal(ref), _seal(flags))


def freeze(frames):
    """Only eight independent native D96/Q6 STILL frames are accepted.

    The caller verifies station identity, static capture and frame receipts.
    Corrupt or duplicated captures should never turn into optical confidence.
    """
    _require(isinstance(frames, (tuple, list)) and len(frames) == 8
             and all(isinstance(f, np.ndarray) and f.dtype == wire.DTYPE and f.shape == HD
                     and f.flags.c_contiguous and not f.flags.writeable for f in frames)
             and not any(np.shares_memory(a, b) for a, b in combinations(frames, 2)),
             "eight_independent_native_still_required")
    for eye in ("left", "right"):
        _require(len({crc32(f[eye].tobytes()) for f in frames}) == 8, "repeated_image")
    return _assess(frames)
