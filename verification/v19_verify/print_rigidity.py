"""Tie internal markings across independently posed, already observed solids.

Only the calibrated image coordinates of reciprocal left landmarks enter the
fit. No pattern template, filename or known package size. The landmark has
a common but unknown normalized position on its face. Eliminate this position
by subtracting the two inverse homographies with their full 2x2 covariance.
All inputs are ephemeral and all returns contain only rigid geometry.
"""
from dataclasses import dataclass
import numpy as np
import cv2

from geometry_v11 import measure, panels
from geometry_v11.panels import need
from geometry_v11.joint import lines, bundle
from geometry_v11.optics import projective as pg
from geometry_v11.v19 import refine
import multi_view_affinity as affinity


def pose_update(pose, order):
    """Six local pose increments and three common log lengths.

    Cancel the disparity-induced size change. Consequently there is no
    independent side-length degree of freedom for any shot.
    """
    P = np.zeros((9,9))
    P[:6,:6] = np.eye(6)
    P[6:,2] = pose.side/pose.cam["baseline_mm"]
    P[6+order,6+np.arange(3)] = pose.side[order]/pose.displacement()
    return P


def local_total(pose, order, step, target):
    turn = cv2.Rodrigues(step[3:6])[0]
    shift = pose.displacement()
    center = (pose.center+shift*np.r_[step[:2],0.])/(1.+step[2]*shift/pose.cam["baseline_mm"])
    return pg.Pose(center, pose.axes@turn.T, target[np.argsort(order)], pose.cam)


def image_xy(pose, ids, uv):
    verts = pose.points()[np.asarray(ids)]
    xyz = verts[0]+uv@(verts[[1,3]]-verts[0])
    return panels.project(xyz,pose.cam)


def inverse(pose, ids, xy):
    """Ray-plane intersection, analytic normalized-coordinate Jacobian."""
    corners,J,_ = pose.differential()
    v = corners[ids]
    xyz = np.empty((len(xy),3,3))
    xyz[:,:,:2] = (v[[1,3]]-v[0]).T
    xyz[:,:,2] = -panels.rays(xy,pose.cam)
    A = np.linalg.inv(xyz)
    coordinates = -A@v[0]
    need(np.all(coordinates[:,2]>60.) and np.max(abs(coordinates[:,:2]-.5))<.55,
         "landmark_left_surface")
    uv = coordinates[:,:2]
    g = J[ids]
    change = g[0]+np.einsum("ab,bcd->acd",uv,g[[1,3]]-g[0])
    deriv = -A[:,:2,:]@change
    noise = A[:,:2,:2]*(coordinates[:,2,None,None]/[pose.cam["fx"],pose.cam["fy"]])
    return uv,deriv,noise@noise.transpose(0,2,1)


@dataclass(frozen=True,repr=False)
class Interlock:
    first: int
    second: int
    ids: tuple
    rays: tuple

    @classmethod
    def observe(cls, first, second, link, features, poses):
        a = next(f for f in features[first] if f.corners==link["face_i"])
        b = next(f for f in features[second] if f.corners==link["face_j"])
        x, y = affinity._mutual(a, b)
        n = link["turns_ccw_j"]
        for _ in range(n):
            y = np.c_[y[:,1], 1.-y[:,0]]
        mapping = affinity._mapping(x,y)
        need(mapping is not None,"lost_landmarks")
        h = mapping[0]
        use = (np.linalg.norm(y-x,axis=1)<=.11)&(np.linalg.norm(x@h[:2]+h[2]-y,axis=1)<=.03)
        need(use.sum()>=6,"sparse_landmarks")
        ids = (np.array(a.corners), np.roll(b.corners,-n))
        rays = tuple(image_xy(poses[i],corners,u[use]) for i,corners,u in
                     zip((first,second),ids,(x,y),strict=True))
        return cls(first,second,ids,rays)

    def linearize(self, poses, design):
        pair = (self.first,self.second)
        rows = [inverse(poses[i],ids,xy) for i,ids,xy in zip(pair,self.ids,self.rays,strict=True)]
        (x,J,C),(y,G,F) = rows
        # One pixel localization noise per eye and a small print-coordinate
        # term. Keep many keypoints on one label from overwhelming native Q6.
        cov = .75**2*(C+F)+np.eye(2)*.004**2
        L = np.linalg.inv(np.linalg.cholesky(cov))
        r = np.einsum("ijk,ik->ij",L,x-y)
        jac = L@(J@design[pair[0]]-G@design[pair[1]])
        wt = min(1.,18./len(r))/np.hypot(1.,np.linalg.norm(r,axis=1)/1.6)
        return r.ravel(),jac.reshape(r.size,-1),np.repeat(wt,2)


@dataclass(repr=False)
class Binding:
    seeds: list
    orders: list
    charts: list
    depth: list
    edges: list
    links: list

    @classmethod
    def bind(cls, snapshots, pairs, features):
        seeds,orders,charts,depth,edges = [],[],[],[],[]
        for state,view,_ in snapshots:
            v = view.pose
            pts = v.points()
            ev = state.evidence
            measured = bundle.quantized_observations(v.cam,pts,*ev.observed)
            need(np.count_nonzero(measured.counts)>=2,"sparse_native")
            rim = refine._ridges(ev.eyes,pts,v.cam)
            seeds.append(v)
            orders.append(view.order)
            charts.append(state.chart)
            depth.append(measured)
            edges.append(refine._Edges([rim]))
        patches = [Interlock.observe(i,j,link,features,seeds) for (i,j),link in pairs.items()]
        return cls(seeds,orders,charts,depth,edges,patches)

    def designs(self, poses):
        n = len(poses)
        design=[]
        for i,(p,order) in enumerate(zip(poses,self.orders,strict=True)):
            G = pose_update(p,order)
            A = np.zeros((9,n*6+3))
            A[:,6*i:6*i+6],A[:,-3:]=G[:,:6],G[:,6:]
            design.append(A)
        return design

    def start(self):
        sizes = np.stack([p.side[o] for p,o in zip(self.seeds,self.orders,strict=True)])
        target = np.median(sizes,axis=0)
        initial=[]
        for p,o in zip(self.seeds,self.orders,strict=True):
            face = lines.facing(p.points(),p.cam).astype(float)
            new = target[np.argsort(o)]
            center = p.center+.5*((new-p.side)*(face[0]-face[1]))@p.axes
            initial.append(pg.Pose(center,p.axes,new,p.cam))
        return target,initial

    def system(self, poses, use_marks):
        designs=self.designs(poses)
        n = designs[0].shape[1]
        h, g = np.zeros((n,n)),np.zeros(n)
        def add(e,j,w):
            t=j.T*w
            h[:]+=t@j
            g[:]+=t@e
        for i,p in enumerate(poses):
            seed,chart,plane = self.seeds[i],self.charts[i],self.depth[i]
            A = designs[i]
            points,J,rot = p.differential()
            xy,D = pg.optical(p.cam,points,J)
            _,H,G = self.edges[i].normal(xy,D,A)
            h+=H
            g+=G
            e,u = pg.native(p,plane,points,J,rot)
            w = plane.inverse_sigma**2
            face = plane.ray[:,3].astype(int)
            mass = np.bincount(face,weights=w)
            add(e,u@A,w/((1.+mass[face]*.025**2)*np.hypot(1.,e/.18)))
            a,t = pg.ground(chart,p,points,J,rot)
            add(a,t@A,1./np.hypot(1.,a/2.))
            # The outer corners are individually bounded. Give a view with
            # one large excursion a say even when the other views are clean.
            m = xy-lines.projection(seed.points(),p.cam)
            rad = np.linalg.norm(m,axis=2)
            weight = .22*(1.+(rad/2.5)**6)
            add(m.ravel(),D.reshape(-1,9)@A,np.repeat(weight.ravel(),2))
            # Absolute scale is constrained by the original physical pair.
            fb = p.cam["baseline_mm"]*p.cam["fx"]
            add(np.array([fb*(1./p.center[2]-1./seed.center[2])]),A[2:3],1./.16**2)
        if use_marks:
            for link in self.links:
                add(*link.linearize(poses,designs))
        return h,g

    def models(self,use_marks):
        target,poses = self.start()
        prior = np.tile([4.,4.,.16,.025,.025,.025],len(poses))
        reg = np.diag(np.r_[prior,[.04]*3]**-2)
        for _ in range(10):
            h,g = self.system(poses,use_marks)
            step = np.linalg.solve(h+reg,-g)
            step *= .72
            target = target*np.exp(step[-3:])
            poses = [local_total(p,self.orders[i],step[i*6:i*6+6],target) for i,p in enumerate(poses)]
            if np.sqrt(step@reg@step)<.001:
                break
        need(target[0]>=target[1],"changed_axis_order")
        return [measure.geometry(target,p.points(),p.cam) for p in poses]
