"""Single-view stereo control: a pure metric scale preserving all left pixels."""
import numpy as np
from ... import measure
from ...panels import need
from . import photometry


def run(visit):
    seed = visit.pose
    pose = seed
    # Zero-centred weak prior in disparity pixels. No physical size prior.
    total = 0.
    networks = (photometry.build((visit,), (), blur=1.45),
                photometry.build((visit,), ()), photometry.build((visit,), (), held=True))
    for net in networks[:2]:
        need(sum(c.use.sum() for c in net.channels) >= 5*photometry.PER, "texture_too_sparse")
        for turn in range(8):
            # In the native local parameterization, the disparity column
            # scales all coordinates about the left optical centre.
            h, b = 1./.30**2, total/.30**2
            for _,_,e,a,c,precision,_ in net.energy([pose], [np.eye(9)]):
                g = a[:,2] - c[:,2]
                h += (g*precision) @ g
                b += (g*precision) @ e
            need(h >= 1./.12**2, "horizontal_texture_uninformative")
            delta = float(-b / h)
            if abs(delta) < 1.e-5:
                break
            total += delta
            need(abs(total) <= .5, "epipolar_shift_too_large")
            pose = pose.step(np.r_[0., 0., delta, np.zeros(6)])
    loss = lambda p: sum(k[-1] for k in networks[-1].energy([p]))
    before, after = loss(seed), loss(pose)
    need(before > 0 and after < before, "held_scale_challenge")
    return measure.geometry(pose.side[[1,2,0]], pose.points(), pose.cam), dict(
        disparity_delta_px=total, held_ratio=after/before)
