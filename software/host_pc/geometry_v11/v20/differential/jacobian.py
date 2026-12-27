"""Derivatives of the existing ground-constrained stereo objective.

One global L,W,H and rig height. Each stop owns tangent translations and
yaw. Camera extrinsics, optical samples, print associations and Q6 rays
stay fixed for the duration of one least-squares fit.
"""
import numpy as np
from ...joint import lines
from ...panels import need
from ..constrained.ground import rigid, ties


def velocity(layout, p):
    """d(centre), d(8 corners), columns in the same order as p."""
    la = layout.layout
    n, k = len(la.x), len(p)
    dc = np.zeros((n,3,k))
    dc[:,:,2] = .5*la.vertical
    dc[:,:,3] = -la.vertical
    c, s = np.cos(p[6::3,None]), np.sin(p[6::3,None])
    u, v = la.x*c+la.y*s, la.y*c-la.x*s
    h, a, b = rigid.BITS.T[:,:,None]
    j = np.empty((n,8,3,k))
    for i in range(n):
        yaw = 6+3*i
        dc[i,:,yaw-2:yaw] = layout.tangent.T
        j[i] = dc[i]
        ia, ib = (0,1) if la.along[i] else (1,0)
        j[i,:,:,ia] = a*u[i]
        j[i,:,:,ib] = b*v[i]
        j[i,:,:,2] += h*la.vertical
        j[i,:,:,yaw] = (a*p[ia])*v[i] - (b*p[ib])*u[i]
    return dc,j


def plane(observation, xyz, velocity, fb):
    """Differentiate fB (ray · n)/(vertex · n), then the bounded Q6 loss."""
    tip = lines.BITS[observation.axis]
    normal = xyz[tip]-xyz[0]
    dn = velocity[tip]-velocity[0]
    start = observation.start
    denom = normal @ xyz[start]
    need(abs(denom)>.01, "grazing_plane")
    grad = normal @ velocity[start] + xyz[start] @ dn
    q = fb*(observation.rays @ normal)/denom
    dq = (observation.rays @ dn)*(fb/denom) - q[:,None]*(grad/denom)
    loss = np.hypot(.12,.4*(q-observation.observed))
    return dq*(observation.mass*.12**2/loss**3)[:,None]


def soft_slope(error, width):
    """Slope of e * sqrt(2 / (1 + hypot(1,e/width)))."""
    z = np.hypot(1.,error/width)
    return .5*(1.+1./z)*np.sqrt(2./(1.+z))


def pixels(visit, pts, dv):
    """d(pixel) in each rectified eye, including the right optical centre."""
    c = visit.cam
    uv = lines.projection(pts,c)
    relative = uv - np.array([[c["cx"],c["cy"]],[c["cx"]-c["d_cx"],c["cy"]]])[:,None,:]
    dxy = dv[:,:2] * np.array([c["fx"],c["fy"]])[None,:,None]
    duv = (dxy-relative[...,None]*dv[:,2:3])/pts[:,2,None,None]
    return uv,duv


def contour(observation, uv, duv):
    """Signed point-line distance with the original one-sided contact term."""
    a,b = observation.edges.T
    start = uv[:,a]
    step = uv[:,b]-start
    d = observation.target-start
    norm2 = np.sum(step*step,axis=-1)
    need(np.all(norm2>lines.EPS**2), "collapsed_segment")
    normal = step[...,[1,0]]*[-1.,1.]/np.sqrt(norm2)[...,None]
    err = (normal*d).sum(axis=-1)
    along = (d*step).sum(axis=-1)/norm2
    # d signed distance equals minus the normal velocity at the
    # orthogonal projection, even when that projection moves along a line.
    ga = np.einsum("eij,eijk->eik",normal,duv[:,a])
    gb = np.einsum("eij,eijk->eik",normal,duv[:,b])
    grad = (ga-gb)*along[...,None]-ga
    contact = ((a|b)&1)==0
    active = soft_slope(err,.75)/(observation.spread*np.sqrt(7.))
    if np.any(contact):
        inside = uv.mean(1)[:,None]-start[:,contact]
        sign = (inside*normal[:,contact]).sum(axis=-1)
        active[:,contact] *= err[:,contact]*sign > 0.
    return (grad*active[...,None]).reshape(-1,grad.shape[-1])


def printing(layout,p,dc,network):
    """Material-to-retina homographies and their derivatives per stop."""
    la = layout.layout
    info = ties.normaliser(la)
    state = layout.print_state(p)
    unit = ties.axes(info,state[:9])
    change = np.stack((unit[1],-unit[0]))*info[2][None,:,None]
    local = network.floor.local(state)
    matrix = np.empty((len(network.planes),3,3))
    jac = np.zeros((len(matrix),len(p),3,3))
    for h,z in enumerate(network.planes):
        k,i = z.axis,z.view
        matrix[h] = ties.frame(z, local[i], unit, la.vertical)
        f = z.focal[:,:3]
        yaw = 6+3*i
        centre = dc[i].copy()
        centre[:,k] += .5*z.side*unit[k,i]
        centre[:,yaw] += .5*z.side*p[k]*change[k,i]
        jac[h,:,:,2] = (f @ centre).T
        jac[h,yaw,:,0] = f @ change[1-k,i]
    return matrix,jac


def xy(xy_, dest, H, dH):
    pix = xy_ @ H.T
    z = pix[:,2,None]
    need(np.all(abs(z)>1.e-9), "ray_at_infinity")
    uv = pix[:,:2]/z
    change = np.einsum("kij,nj->nik",dH,xy_)
    return uv-dest[:,:2], (change[:,:2]-uv[...,None]*change[:,2:3])/z[...,None]


def transfer(layout,p,dc,network,mass):
    """Both transfer directions. d(BA^-1) = (dB - BA^-1 dA) A^-1."""
    m,j = printing(layout,p,dc,network)
    inv = np.linalg.inv(m)
    pairs = network.pairs
    idx = np.array([(t.source,t.dest) for t in pairs],dtype=int)
    both = np.vstack((idx,idx[:,::-1]))
    a,b = both.T
    h = m[b] @ inv[a]
    dh = (j[b]-h[:,None] @ j[a]) @ inv[a,None]
    grad, errors = [],[]
    for k,t in enumerate(pairs):
        n = k+len(pairs)
        f, df = xy(t.p,t.q,h[k],dh[k])
        r, dr = xy(t.q,t.p,h[n],dh[n])
        errors.append(np.column_stack((f,r)))
        grad.append(np.concatenate((df,dr),1))
    errors = np.concatenate(errors).ravel()
    return np.concatenate(grad).reshape(-1,len(p))*(mass*soft_slope(errors,.35))[:,None]


def jacobian(layout, visits, fb, sigma, network, mass, p):
    dc,j = velocity(layout,p)
    floor = np.zeros((1,len(p)))
    floor[0,3] = 1./sigma
    parts = [floor]
    for v,corners,dv in zip(visits,layout.vertices(p),j,strict=True):
        parts.extend(plane(q,corners,dv,fb) for q in v.constraints)
        if v.contour is not None:
            parts.append(contour(v.contour,*pixels(v,corners,dv)))
    if network is not None:
        parts.append(transfer(layout,p,dc,network,mass))
    return np.concatenate(parts)
