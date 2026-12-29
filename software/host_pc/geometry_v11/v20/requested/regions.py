"""Row-ordered flood fill for diagnostic acquisition from the native depth grid.

The reference perimeter.Scene is frozen with earlier development results.
Only the scan of seed positions changes. Reuse its existing optical fields,
support and original foreground output order; never downsample the cloud.
"""
import cv2
import numpy as np

from ...panels import need
from .. import edge_fit,still_fast


def remaining(seeds,mask):
    """Yield exactly the next unclaimed seed after the previous component.

    The mask is monotone in occupancy. A component claimed on one row
    can mark many future rows; gather each row only when we reach it.
    A later seed within this row may already have been claimed too.
    """
    for y in np.flatnonzero(seeds.any(1)).tolist():
        marked = mask[y+1,1:-1]
        available = (seeds[y]!=0) & (marked==0)
        for x in np.flatnonzero(available).tolist():
            if not marked[x]:
                yield y,x


class Ordered:
    def __init__(self,source):
        self.source = source

    def __getattr__(self,name):
        return getattr(self.source,name)

    def foreground(self):
        s = self.source
        need(s.ground is not None,"no_support")
        terrain = s.rays @ s.ground.disparity
        fg = s.code-terrain > max(.38,5.*s.ground.residual)
        occupied = np.zeros(s.shape,np.uint8)
        x,y = (s.uv//s.step).T
        occupied[y[fg],x[fg]] = 1
        depth = np.zeros(s.shape,np.float32)
        depth[y,x] = s.code
        mask = np.pad(1-occupied,1,constant_values=1)
        seeds = cv2.erode(occupied,np.ones((3,3),np.uint8))
        slope = s.step*np.linalg.norm(s.ground.disparity[:2])/s.cam["fy"]
        step = float(np.clip(slope+3.*s.ground.residual,.75,1.5))
        groups = []
        for sy,sx in remaining(seeds,mask):
            area,_,_,(u,v,w,h) = cv2.floodFill(
                depth,mask,(sx,sy),-1.,step,step,8|cv2.FLOODFILL_MASK_ONLY|(2<<8))
            region = mask[v+1:v+1+h,u+1:u+1+w]
            if (min(w,h)>=7 and area>max(120,.22*w*h) and min(u,v)>=2
                    and u+w<mask.shape[1]-3 and v+h<mask.shape[0]-3):
                groups.append((area,np.flatnonzero(mask[y+1,x+1]==2)))
            region[region==2] = 1
        need(groups,"no_standing_object")
        groups.sort(key=lambda z:-z[0])
        need(len(groups)==1 or groups[0][0]>2*groups[1][0],"ambiguous_objects")
        selection = groups[0][1]
        need(len(selection)>=80,"missing_body")
        return s.rays[selection]*(s.fb/s.code[selection,None])


class _Revocable(edge_fit.Supported):
    """Keep the original solve but stop between the two wall refits."""
    def __init__(self,scene,checkpoint):
        self._checkpoint = checkpoint
        checkpoint()
        super().__init__(Ordered(scene))

    def _pose(self, ends):
        self._checkpoint()
        return super()._pose(ends)

    def _positions(self, vertices):
        self._checkpoint()
        return super()._positions(vertices)

    def start(self):
        self._checkpoint()
        initial = super().start()
        self._checkpoint()
        return initial


def refit(first,cam,*,checkpoint=None):
    if checkpoint is None:
        return still_fast._prepare(first,cam,lambda s:edge_fit.Supported(Ordered(s)))
    checkpoint()
    return still_fast._prepare(first,cam,lambda s:_Revocable(s,checkpoint))
