"""Two-point 13-column differences for the first two 720p fitting stages.

Vectorise the same forward perturbations as the independent solver. Both
the base function and the third-stage analytic linearization remain
unchanged. This routine has no image access or history of prior sessions.
"""
import numpy as np

from ...joint import lines
from ...panels import need
from .. import rigid, translation, faceprint
from ..faceprint import ties


def samples(p):
    """Float64 forward step and representable increment; no rounding of p."""
    need(p.shape == (13,) and p.dtype==np.float64, "bad_ground_state")
    step = np.sqrt(np.finfo(float).eps)*np.where(p>=0.,1.,-1.)*np.maximum(1.,np.abs(p))
    states = np.tile(p,(len(p),1))
    i = np.arange(len(p))
    states[i,i] += step
    return states, states[i,i]-p


def vertices(g, states):
    need(np.isfinite(states).all() and states[:,:4].min()>0.
         and (states[:,0]>=states[:,1]).all(), "axis_inversion")
    la = g.layout
    yaw = states[:,6::3,None]
    co,si = np.cos(yaw),np.sin(yaw)
    u = (la.x*co+la.y*si)*np.where(la.along,states[:,0:1],states[:,1:2])[:,:,None]
    v = (la.y*co-la.x*si)*np.where(la.along,states[:,1:2],states[:,0:1])[:,:,None]
    h = np.broadcast_to(states[:,2,None,None]*la.vertical,u.shape)
    poses = states[:,4:].reshape(-1,3,3)
    c = poses[:,:,:2] @ g.tangent+la.vertical*(.5*states[:,2]-states[:,3])[:,None,None]
    pts = c[:,:,None]+rigid.BITS @ np.stack((h,u,v),axis=2)
    need((pts[...,2]>0.).all(), "behind_sensor")
    return pts,c


def images(visit, corners, fb):
    """One batch. Preserve the original observation and residual order."""
    parts = []
    for plane in visit.constraints:
        n = corners[:,lines.BITS[plane.axis]] - corners[:,0]
        # Keep matrix-vector (not matrix-matrix) products. The final bit
        # of a dot product matters for the subsequent forward difference.
        denominator = np.array([a@b for a,b in zip(n,corners[:,plane.start],strict=True)])
        need((abs(denominator)>.01).all(),"grazing_plane")
        response = np.stack([plane.rays@a for a in n])
        e = fb*response/denominator[:,None]-plane.observed
        parts.append(plane.mass*e/np.hypot(.12,e*.4))
    edge = visit.contour
    if edge is not None:
        uv = lines.projection(corners,visit.cam).transpose(1,0,2,3)
        a,b = edge.edges.T
        origin = uv[:,:,a]
        step = uv[:,:,b]-origin
        diff = edge.target-origin
        e = (step[...,0]*diff[...,1]-step[...,1]*diff[...,0])/np.maximum(
            lines.EPS,np.hypot(step[...,0],step[...,1]))
        contact = ((a|b)&1)==0
        if contact.any():
            inside = uv.mean(2)[:,:,None]-origin[:,:,contact]
            walk = step[:,:,contact]
            sign = walk[...,0]*inside[...,1]-walk[...,1]*inside[...,0]
            bottom = e[:,:,contact]
            e[:,:,contact] = np.where(bottom*sign>0.,bottom,0.)
        robust = np.sqrt(2./(np.hypot(1.,e/.75)+1.))
        parts.append((e*robust/(edge.spread*np.sqrt(7.))).reshape(len(corners),-1))
    need(parts,"unobserved_visit")
    return np.concatenate(parts,axis=1)


class Transfers:
    """Pre-assemble the constant metadata of rectified print observations."""
    def __init__(self, network):
        faceprint.informative(network)
        self.network = network
        self.planes = network.planes
        self.i = np.array([z.view for z in self.planes])
        self.n = np.array([z.axis for z in self.planes])
        self.side = np.array([z.side for z in self.planes])
        self.focal = np.stack([z.focal for z in self.planes])
        self.basis = ties.normaliser(network.floor.layout)
        self.weights = np.concatenate([np.full(4*len(t.p),np.sqrt(min(1.,20./len(t.p))))
                                       for t in network.pairs])

    def errors(self, states, centers, tangent):
        # Same zero-sum translation contrasts, including floating-point
        # round-off. Using centers directly would change patch reassociation.
        floor = self.network.floor
        delta = translation.C.T @ centers @ tangent.T
        offsets = translation.C @ delta @ floor.plane
        local = centers.mean(1)[:,None]+offsets
        x,y,sign = self.basis
        angle = (states[:,6::3]*sign)[:,:,None]
        co,si = np.cos(angle),np.sin(angle)
        pair = np.stack((co*x+si*y,co*y-si*x),axis=1)
        k,j = self.n,self.i
        p = local[:,j]+self.side[None,:,None]*pair[:,k,j]*states[:,k,None]/2
        orient = np.stack([pair[:,1-k,j],
                           np.broadcast_to(-floor.layout.vertical,p.shape),p],axis=-1)
        mat = self.focal[:,:,:3] @ orient
        mat[:,:,:,2] += self.focal[:,:,3]
        inv = np.linalg.inv(mat)

        def project(points,truth,M):
            rays = points @ M.swapaxes(-1,-2)
            need((abs(rays[:,:,2])>1e-9).all(),"ray_at_infinity")
            return rays[:,:,:2]/rays[:,:,2,None]-truth[:,:2]

        rows = []
        for t in self.network.pairs:
            a,b = t.source,t.dest
            fwd = project(t.p,t.q,mat[:,b] @ inv[:,a])
            bwd = project(t.q,t.p,mat[:,a] @ inv[:,b])
            rows.append(np.concatenate((fwd,bwd),axis=2).reshape(len(states),-1))
        e = np.concatenate(rows,axis=1)
        return self.weights*e*np.sqrt(2./(1.+np.hypot(1.,e/.35)))


class Columns:
    """Numerical Jacobian for a three-stop block problem.

    Each stop sees four common variables and only its own three local
    variables. Changes at other stops are exactly zero in this block.
    Cross-view transfer terms still depend on all thirteen perturbations.
    """
    def __init__(self,layout,visits,cam,network,residual):
        self.layout,self.visits = layout,visits
        need(len(visits)==3,"three_static_visits_required")
        self.fb = cam["fx"]*cam["baseline_mm"]
        self.links = Transfers(network) if network is not None else None
        self.fun = residual
        self.sigma = max(.85,.004*layout.above)
        self.last = None

    def residual(self,p):
        value = self.fun(p)
        self.last = (p.tobytes(),value.copy())
        return value

    def jacobian(self,p):
        probes,dx = samples(p)
        value = (self.last[1] if self.last is not None and p.tobytes()==self.last[0]
                 else self.residual(p))
        xyz,centers = vertices(self.layout,probes)
        out = np.zeros((13,len(value)),dtype=np.float64)
        out[:,0] = (probes[:,3]-self.layout.above)/self.sigma-value[0]
        pos = 1
        for k,visit in enumerate(self.visits):
            local = 4+k*3
            cols = [0,1,2,3,local,local+1,local+2]
            r = images(visit,xyz[cols,k],self.fb)
            end = pos+r.shape[1]
            out[cols,pos:end] = r-value[pos:end]
            pos = end
        if self.links is not None:
            r = self.links.errors(probes,centers,self.layout.tangent)
            out[:,pos:] = r-value[pos:]
            pos += r.shape[1]
        need(pos==len(value),"wrong_residual_size")
        out /= dx[:,None]
        return out.T
