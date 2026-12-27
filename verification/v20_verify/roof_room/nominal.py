"""Pre-capture calculation for nominal boxes. No data, device or file IO."""
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"rim_scale"))
from preflight import camera, lines
from geometry_v11.v20 import roof_room as room

# Use the existing acquisition envelope. At every candidate height the
# centre-to-centre distance stays fixed. No measured dimensions enter a fit.
ANGLES = np.array([32.,52.,72.])
TEST = np.r_[ANGLES[:,None]+np.arange(-2.,2.1,.5),
             -ANGLES[:,None]+np.arange(-2.,2.1,.5)].ravel()
SCENES = ((1000,300,150,180),(2000,420,210,320),(3000,420,210,320))


def setup(c, scene, height, angles=TEST):
    distance,length,width,high = scene
    y = height-high*.5
    if abs(y)>=distance:
        raise ValueError("height_outside_sphere")
    ground = np.sqrt(distance**2-y**2)
    pitch = np.arctan2(y,ground)
    co,si = np.cos(pitch),np.sin(pitch)
    a = np.deg2rad(angles)
    x,z = np.cos(a),np.sin(a)
    up = np.broadcast_to([0.,-co,-si],(len(a),3))
    along = np.stack([x,-si*z,co*z],axis=1)
    across = np.stack([-z,-si*x,co*x],axis=1)
    axes = np.stack((up,along,across),axis=1)
    pts = [c["baseline_mm"]*.5,0.,distance]+(
        (lines.COEFFICIENTS-.5)*[high,length,width]) @ axes
    if not np.allclose(-np.sum(pts[:,0]*up,axis=1),height):
        raise ValueError("wrong_ground_plane")
    rows = room._evaluate(pts,c)
    return dict(height=int(height),ground=round(float(ground),1),pitch=round(float(np.degrees(pitch)),2),
                count=sum(r["reason"]=="covered" for r in rows),
                minimum_samples=min(r["roof_samples"] for r in rows),
                half_span=round(max(r["max_delta_px"] or np.inf for r in rows),3))


def table():
    for scene in SCENES:
        for mode in ("vga","hd"):
            c = camera(mode)
            original = setup(c,scene,435)
            proposals = [setup(c,scene,h) for h in range(350,1001,50)]
            good = [p for p in proposals if p["count"]==len(TEST)]
            print(scene[0],mode,"original",original)
            print("first",next(iter(good),None),"admissible_mm",[r["height"] for r in good])


if __name__=="__main__":
    table()
