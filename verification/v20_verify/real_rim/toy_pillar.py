"""Synthetic boundary and floor challenge. No real rows or other archives."""
import memory_guard as guard

if __name__ == "__main__":
    guard.restrict()

from toy import CAM, cv2, np, toy, frames_for, scene
from geometry_v11 import field_corner
from geometry_v11.v20.real_rim import pillar


def card(sequence):
    """A separate flat vertical panel. No rear face or measured corner."""
    pose = toy()
    depth, lo, hi = 760., 47., 174.
    n = pose.axes[0]
    base = CAM["cy"]+CAM["fy"]*(-325./depth-n[2])/n[1]
    d = CAM["fx"]*CAM["baseline_mm"]/depth+CAM["d_cx"]
    for image in sequence:
        image.flags.writeable = True
        for k, name in enumerate(("left", "right")):
            start, end = int(round(lo-k*d)), int(round(hi-k*d))
            box = np.s_[96:int(base)+1, start:end]
            image[name][box] = image["raw_"+name][box] = 155
            if k == 0:
                image["disp_q"][box] = int(round(d*64.))
                image["conf"][box] = 0xc2
        image.flags.writeable = False


def check_projection():
    pose = toy()
    chart = field_corner.Chart((pose.axes[0], 325.), CAM)
    back = pillar.to_lid(chart, pose).box(chart)
    np.testing.assert_allclose(back["corners"], pose.points(), atol=1.e-8)
    lift = 2.
    altered = pillar.projective.Pose(pose.center+pose.axes[0]*lift,
                                    pose.axes, pose.side, CAM)
    from types import SimpleNamespace
    locked = pillar.floor_start(SimpleNamespace(ground=chart), altered)
    assert np.max(abs(locked.points()[::2]@chart.n+325.)) < 1.e-7
    np.testing.assert_allclose(locked.points()[1::2], altered.points()[1::2], atol=1.e-8)


def evaluate(title, frames, target):
    results = {**scene.propose(frames, CAM), **pillar.propose(frames, CAM)}
    summary = {}
    for key, model in results.items():
        if "reason" in model:
            summary[key] = model["reason"]
        else:
            err = np.max(abs(np.asarray(model["dims"])/target-1.))
            summary[key] = round(100.*float(err), 4)
    print(title, summary)
    return results


def main():
    check_projection()
    pose = toy()
    frames = frames_for(pose)
    target = pose.side[[1, 2, 0]]
    evaluate("uncluttered", frames, target)
    card(frames)
    evaluate("flat distractor", frames, target)
    # An in-frame object can be visible in both images and still lack a
    # reliable half-burst. Neither camera is allowed to manufacture Q6.
    for f in frames[4:]:
        f.flags.writeable = True
        f["conf"][:] = 0
        f.flags.writeable = False
    refused = evaluate("last 4 untrusted", frames, target)
    assert all("reason" in r for r in refused.values())
    print("checks", guard.peak())


if __name__ == "__main__":
    main()
