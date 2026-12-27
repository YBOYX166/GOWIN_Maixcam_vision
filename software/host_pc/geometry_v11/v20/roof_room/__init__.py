"""A geometric setup check. No observed depth, target labels or images.

For a static upright box, ask whether a new camera height and pitch could
let one whole stereo cost window fit on each of the three visible faces.
It does not modify a reconstruction, select valid pixels or lift a veto.
"""
import numpy as np

from ...joint import lines
from ...optics.projective import Pose
from ...panels import need
from ..hd_probe import camera

# Each suggestion describes a NEW placement, never a continuation of
# a previous measurement. Test discrete heights and re-aim the complete rig.
LIFTS = np.arange(0, 501, 50, dtype=float)
HALF = .5
GRID = ((np.indices((16, 16)).reshape(2, -1).T + .5) / 16.)


def _valid_camera(cam):
    need(("width" in cam)==("height" in cam), "missing_size")
    return camera({"width":640, "height":480, **cam})


def _inside(quad, xy, rx):
    # A horizontal x vertical half-window must be inside every edge.
    edges = np.roll(quad, -1, axis=1)-quad
    perp = edges[...,::-1]*[-1.,1.]
    offset = (quad*perp).sum(2)
    sense = np.sign((perp*quad.mean(1,keepdims=True)).sum(2)-offset)
    margin = abs(perp) @ np.array([rx,5.])
    dist = (xy @ perp.transpose(0,2,1)-offset[:,None])*sense[:,None]
    return ((abs(sense.sum(1))==4) &
            (np.linalg.norm(edges,axis=2).min(1)>1e-6))[:,None] & (
                dist>=margin[:,None]+1e-7).all(2)


def _cover(xyz, axes, lens, visible, xy, cam, k):
    """Lower bound from actual integer centres, including right-eye rounding."""
    bit = 1<<k
    u,v = other = [j for j in range(3) if j!=k]
    i = np.arange(len(xyz))
    first = bit*visible[1,:,k].astype(int)
    ids = first[:,None] + [0, 1<<u, (1<<u)+(1<<v), 1<<v]
    base = xyz[i,first]
    scales = lens[:,other]
    tangents = axes[:,other]
    pts = base[:,None]+(GRID*scales[:,None]) @ tangents
    f = np.array([cam["fx"],cam["fy"]])
    c = np.array([cam["cx"],cam["cy"]])
    left = np.rint(pts[:,:,:2]*f/np.maximum(1.,pts[:,:,2:])+c)
    rays = np.concatenate(((left-c)/f, np.ones((*left.shape[:2],1))),axis=2)
    n = axes[:,k]
    num = np.sum(base*n,axis=1)
    denom = (rays*n[:,None]).sum(2)
    z = np.divide(num[:,None],denom,out=np.zeros_like(denom),where=abs(denom)>1e-9)
    d = cam["fx"]*cam["baseline_mm"]/np.maximum(z,1.)+cam["d_cx"]
    right = left.copy()
    right[:,:,0] -= np.rint(d)
    keep = (z>60.) & (d>1.) & (d<94.)
    keep &= _inside(xy[0,i[:,None],ids],left,5.)
    keep &= _inside(xy[1,i[:,None],ids],right,6.)
    keep &= (visible[1,:,k] if k==0 else visible[:,:,k].any(0))[:,None]
    actual = (rays*z[:,:,None]-base[:,None]) @ tangents.transpose(0,2,1)/scales[:,None]
    cells = np.clip(actual*4.,0.,3.).astype(np.int32)
    # A centre can occur several times when a face is thin. Count it once.
    index = np.sort(np.where(keep,left[:,:,1]*cam["width"]+left[:,:,0],-1.),axis=1)
    count = (np.diff(index,axis=1,prepend=-1.)>0).sum(1)
    cell = cells[:,:,0]*4+cells[:,:,1]
    occupied = np.sort(np.where(keep,cell,-1),axis=1)
    blocks = (np.diff(occupied,axis=1,prepend=-1)>0).sum(1)
    low = np.where(keep[:,:,None],cells,4).min(1)
    high = np.where(keep[:,:,None],cells,-1).max(1)
    return count, (count>=12) & (blocks>=4) & (high>low).all(1)


def _setups(points, up, reference, c):
    # Pitch around the baseline. Re-aim at the common 3-D reference, not
    # at the centre of each stop, even when the carton slipped on the floor.
    shift = LIFTS[:,None]*up
    delta = reference-shift
    target = np.arctan2((c["height"]-1)*.5-c["cy"], c["fy"])
    angles = np.arctan2(delta[:,1],delta[:,2])-target
    angles = np.r_[0., angles]
    shift = np.vstack((np.zeros(3),shift))
    co,si = np.cos(angles),np.sin(angles)
    rot = np.broadcast_to(np.eye(3),(len(co),3,3)).copy()
    rot[:,1,1],rot[:,1,2],rot[:,2,1],rot[:,2,2] = co,-si,si,co
    return (points-shift[:,None]) @ rot.transpose(0,2,1), angles


def _evaluate(xyz,c):
    b = c["baseline_mm"]
    raw = xyz[:,lines.BITS]-xyz[:,0,None]
    lens = np.linalg.norm(raw,axis=2)
    axes = raw/lens[:,:,None]
    z = np.maximum(xyz[:,:,2], 1.)
    d = c["fx"]*b/z+c["d_cx"]
    left = xyz[:,:,:2]*[c["fx"],c["fy"]]/z[:,:,None]+[c["cx"],c["cy"]]
    right = left.copy()
    right[:,:,0] -= d
    xy = np.stack([left,right])
    border = np.array([c["width"],c["height"]])-8.
    fits = ((xy>=8.) & (xy<border)).all((0,2,3))
    fits &= ((z>60.) & (d>1.) & (d<94.)).all(1)
    eyes = np.array([[0.,0.,0.],[b,0.,0.]])
    depth = np.einsum("nji,nei->nej",axes,eyes-xyz[:,0,None])
    visible = np.stack([depth.max(1)<0.,depth.min(1)>lens])
    cover = [_cover(xyz,axes,lens,visible,xy,c,k) for k in range(3)]
    # In either eye disparity is affine on a plane. Use the correct
    # signed distance to each optical centre and both focal lengths.
    clear = depth[:,:,0]-lens[:,0,None]
    normal = np.abs(axes[:,0,:2])
    half = b*(normal[:,0,None]*[5.,6.]+normal[:,1,None]*(5.*c["fx"]/c["fy"]))
    change = np.divide(half,clear,out=np.full_like(half,np.inf),where=clear>0.)
    swing = change.max(1)
    good_walls = cover[1][1] & cover[2][1]
    rows = []
    for i in range(len(xyz)):
        reason = ("framing" if not fits[i] else
                  "hidden" if not visible[1,i,0] else
                  "footprint" if not cover[0][1][i] else
                  "slope" if swing[i]>HALF else
                  "wall" if not good_walls[i] else "covered")
        rows.append(dict(reason=reason,wall_samples=bool(good_walls[i]),
                         roof_samples=int(cover[0][0][i]),roof_spread=bool(cover[0][1][i]),
                         max_delta_px=float(swing[i]) if np.isfinite(swing[i]) else None))
    return rows


def survey(corners, cam):
    """Forecast from 1 to 3 already measured poses. Never emits dimensions.

    Trial zero is the original setup. Trial one re-aims only. The remaining
    trials raise both cameras along the same estimated vertical in 5 cm
    steps. A cue requires a common setup for all supplied poses.
    """
    c = _valid_camera(cam)
    need(isinstance(corners,(list,tuple)) and 1<=len(corners)<=3, "invalid_count")
    poses = [Pose.read(p,c) for p in corners]
    normals = np.array([p.axes[0] for p in poses])
    need((normals[:,1]<0.).all(),"up_unknown")
    up = normals.mean(0)
    up /= np.linalg.norm(up)
    centers = np.array([p.center for p in poses])
    reference = np.median(centers,axis=0)
    views = []
    for p in poses:
        xyz,angles = _setups(p.points(),up,reference,c)
        views.append(_evaluate(xyz,c))
    ok = [all(row["reason"]=="covered" for row in rows)
          for rows in zip(*views,strict=True)]
    now = [v[0] for v in views]
    result = dict(diagnostic_only=True, simulated=True, metric_authorized=False,
                  accuracy_verified=False, views=now, suggested=None, status="current")
    if ok[0]:
        return result
    # A shared ground normal and height are necessary for a joint lift.
    h = np.array([-p.points()[0]@p.axes[0] for p in poses])
    if (np.ptp(h) > max(6.,float(np.median(h))*.03)
            or np.linalg.norm(np.ptp(normals,axis=0))>=np.sin(np.deg2rad(2.))):
        return dict(result,status="different_floor")
    for i,d in enumerate(LIFTS,1):
        if ok[i]:
            return dict(result,status="next_setup",
                        suggested=dict(lift_mm=int(d),pitch_change_deg=float(np.degrees(angles[i])),
                                       views=[v[i] for v in views]))
    return dict(result,status="no_common_setup")
