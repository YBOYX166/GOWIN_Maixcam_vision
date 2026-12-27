"""Forward projection into a native raw sensor with a bound warp32 table.

Subpixel points use the continuous interpolant of the measured Q4 nodes.
Integer RTL interpolation rounds once more. Geometry never consults RGB or
Y values to invent the camera registration.
"""
from dataclasses import dataclass
from hashlib import sha256

import numpy as np

from ...panels import need
from ..registration.faces import Local


@dataclass(frozen=True, repr=False)
class Map(Local):
    table: np.ndarray

    @classmethod
    def read(cls, raw, digest):
        data = bytes(raw)
        need(len(data) == 81 * 46 * 8 and sha256(data).hexdigest() == digest,
             "warp32_binding")
        grid = np.frombuffer(data, dtype="<i2").reshape(46, 81, 2, 2)
        y = grid[..., 1].astype("i") - np.arange(46)[:, None, None]*256
        need(y.min() >= -192 and y.max() <= 191, "warp32_row_budget")
        # Sufficient condition for a local chart with a unique inverse.
        p = grid.astype(float) / 16.
        dx, dy = np.diff(p, axis=1)/16., np.diff(p, axis=0)/16.
        for a in (dx[:-1], dx[1:]):
            for b in (dy[:, :-1], dy[:, 1:]):
                norm = np.sum((a-[1., 0.])**2+(b-[0., 1.])**2, axis=-1)
                need(norm.max() < .50, "unbounded_local_warp")
        p.flags.writeable = False
        return cls(p)

    def forward(self, eye, uv):
        """Evaluate raw coordinates, Jacobian and inverse Jacobian."""
        p = np.asarray(uv).reshape(-1, 2) / 16.
        i, j = np.floor(p).astype(int).T
        need(i.min() >= 0 and j.min() >= 0 and i.max() < 80 and j.max() < 45,
             "outside_calibration")
        x, y = (p - np.floor(p)).T[..., None]
        a, b = self.table[j, i, eye], self.table[j, i+1, eye]
        c, d = self.table[j+1, i, eye], self.table[j+1, i+1, eye]
        xy = d+a-b-c
        out = a + x*(b-a) + y*(c-a) + x*y*xy
        jac = np.stack((b-a + y*xy, c-a + x*xy), -1) / 16.
        inv = jac[:, ::-1, ::-1].transpose(0, 2, 1) * np.array([[1., -1.], [-1., 1.]])
        det = jac[:, 0, 0]*jac[:, 1, 1] - jac[:, 0, 1]*jac[:, 1, 0]
        need(det.min() > .15, "folded_warp")
        return out, jac, inv/det[:, None, None]

    def inverse(self, eye, xy, initial):
        """Recover rectified rays at the *integer* raw pixel centres."""
        uv = initial
        for _ in range(4):
            pred, _, inv = self.forward(eye, uv)
            err = pred - xy
            if np.max(abs(err)) < 1.e-5:
                break
            uv = uv - np.einsum("nij,nj->ni", inv, err)
        need(abs(err).max() < .001, "inverse_warp")
        return uv, inv
