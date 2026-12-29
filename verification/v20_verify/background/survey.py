"""Independent landmarks across four real cameras/epochs, no tuning on boxes.

Read front/back groups of four, enforce disjoint image neighbourhoods, then
ask if an additive disparity offset is separately observable at each rig.
Only aggregate counts and dimensionless/physical sensitivities are output.
"""
import itertools
from collections import Counter

import inventory as inv
import observability as obs
from inventory import need, np, lm, cv2


def independent(first,last):
    """Disjoint spatial patches in all four views, no shared landmarks."""
    if not len(first) or not len(last):
        return first,last[:0]
    col,row = np.floor(first[:,0,0]/[80.,60.]).astype(int).T
    train = first[(col+row)%2==0]
    if not len(train):
        return train,last[:0]
    mask = np.ones(len(last),bool)
    for i,j in itertools.product(range(2),repeat=2):
        a,b = last[:,i,j],train[:,i,j]
        for start in range(0,len(a),48):
            gap = np.max(abs(a[start:start+48,None]-b),axis=-1)
            mask[start:start+48] &= (gap>=24.).all(axis=1)
    return train,last[mask]


def challenge(matched,model,cam):
    """Predict both right projections from left rays and solved rig motion.

    Validation depth is triangulated using the two different LEFT locations
    only, not either right landmark. Reject missing depth and bad matches.
    """
    R,t,bias = model
    K = obs.camera(cam)
    x,y = [np.ascontiguousarray(matched[:,j,0].T) for j in (0,1)]
    xyz = cv2.triangulatePoints(K@np.eye(3,4),K@np.column_stack([R,t]),x,y).T
    need(np.min(abs(xyz[:,3]))>1.e-8,"untriangulable")
    p = xyz[:,:3]/xyz[:,3:]
    q = p@R.T+t
    a = obs.stereo(p,cam,bias[0])[0].reshape(-1,2,2)
    b = obs.stereo(q,cam,bias[1])[0].reshape(-1,2,2)
    residual = np.stack((a,b),axis=1)-matched
    need(np.percentile(abs(residual[:,:,0]),90)<1.,"poor_left_transfer")
    return np.percentile(abs(residual[:,:,1,0]),[50,90],axis=0)


def evaluate(a,b,cam):
    early = lm.matches(a[0],b[0])
    late = lm.matches(a[1],b[1])
    need(len(early)>=4 and len(late)>=4,"too_few_cycles")
    train,test = independent(early,late)
    need(len(train)>=12 and len(test)>=8,"too_few_disjoint")
    for j in range(2):
        u,v,count = lm.envelope(train[:,j,0])
        need(count>=6 and u>=160 and v>=100 and lm.quadrants(test[:,j,0])>=4,"narrow_footprint")
    verdict, state = obs.observable(train,cam)
    if not verdict["ok"]:
        return verdict
    before = challenge(test,(*state[:2],np.zeros(2)),cam)
    after = challenge(test,obs.train(state,cam),cam)
    # This only nominates a relationship for a future independent experiment.
    # No angular correction, scale change or calibration authority here.
    if (after<before).all():
        return dict(verdict,reason="improved_held_out_projection")
    return dict(verdict,ok=False,reason="not_better_in_both_locations")


def check(views,cam):
    counts = Counter()
    signals = []
    for a,b in itertools.combinations(views,2):
        inv.room()
        try:
            record = evaluate(a,b,cam)
            reason = record["reason"]
            if record.get("sigma_px") is not None:
                signals.append(record["sigma_px"])
        except ValueError as exc:
            reason = str(exc)
            need(reason in {"too_few_cycles","too_few_disjoint","narrow_footprint",
                    "insufficient_motion_witnesses","not_rigid","impossible_transform",
                    "behind_camera","unstable_motion","indeterminate_bias","indeterminate_depth",
                    "rigid_nullspace","large_step","untriangulable","poor_left_transfer","far_limit"},
                 "unexpected refusal: "+reason)
        counts[reason] += 1
    need(sum(counts.values())==351 and inv.ungraded(),"incomplete_e97")
    return dict(outcomes=dict(counts),finite_sensitivity=len(signals),
                best_sigma_px=min(signals,default=None), peak_mib=inv.room(),
                groups=27, pairs=216, blind=False, authority=False, development=True)


if __name__=="__main__":
    features,cam = inv.prepare()
    inv.report(features)
    print(check(features.values(),cam))
