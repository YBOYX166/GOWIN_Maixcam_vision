"""Owner-only synthetic motion plan. No observed pixels, scores or estimator.

Build once. Even motion frames are fully re-rendered from the original
physical camera rays. Static frames use independent sensor-noise draws.
"""
from itertools import groupby, islice
from math import atan2
from secrets import randbits

from movie_reader import COUNT, N, IDS, KIND, io, np, require, stamp
from recipe import create, rotation, axes, SIGN
from render import eyes
from radiance import exposures, SAMPLES


def _ease(position, count):
    # Zero lateral/angular speed at both stops. The starts and stops
    # themselves belong to the adjacent static runs, not a copied template.
    u=(position+1.)/(count+1.)
    return u*u*(3.-2.*u)


def _timing(rng):
    lead,tail = map(int,rng.integers(11,13,2))
    a,b = map(int,rng.integers(155,157,2))
    c = max(a,b)+12+int(rng.integers(0,2))
    u,v = map(int,rng.integers(36,39,2))
    gap = COUNT-sum([lead,tail,a,b,c,u,v])
    arrive=gap//2+(int(rng.integers(-1,2)) if gap>=26 else 0)
    leave=gap-arrive
    require(12<=min(arrive,leave)<=max(arrive,leave)<=20,"schedule_budget")
    return lead,arrive,a,u,b,v,c,leave,tail


def build(seed, lenses):
    require(type(seed) is int and 0<=seed<2**128,"synthetic_seed")
    scene=create(seed,1000,lenses)
    lead=next(x["group"] for x in scene["groups"] if x["material"]=="A")
    dims=scene["slots"][4*lead]["object"]["dims"]
    length,width,height = dims
    rng=np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(2801,)))
    cal=scene["common"]
    mid=np.asarray(cal["midpoint"])
    radius=rng.uniform(1320.,1530.)
    level=rng.uniform(572.,649.)
    vertical=level-.5*height
    lateral=rng.uniform(-.018,.018)*radius
    ahead=np.sqrt(radius**2-vertical**2-lateral**2)
    local=np.array([lateral,vertical,ahead])
    R=rotation(atan2(vertical,ahead)+np.deg2rad(rng.uniform(-1.,1.)),
               np.deg2rad(rng.uniform(-.7,.7)))
    cal.update(rotation=R.tolist(),elevation=level,back=float(ahead+rng.uniform(1120.,1580.)))
    angles=(np.array([25.,46.,67.])+rng.uniform(-.85,.85,3))*rng.choice([-1,1])
    if rng.integers(0,2):
        angles=angles[::-1]
    lead,arrive,a,u,b,v,c,leave,tail=_timing(rng)
    ends=[np.array([rng.choice([-1,1])*rng.uniform(1110.,1180.),vertical,
                    ahead*rng.uniform(.45,.51)]) for _ in range(2)]
    frames=[]
    extent=np.array([height,length,width])

    def append(phase, point=None, yaw=None, stop=None):
        body=None
        if point is not None:
            basis=axes(np.deg2rad(yaw))
            center=mid+R@point
            verts=center+((SIGN*extent)@basis)@R.T
            body=dict(identity=0,repeated=False,dims=dims,center_local=point.tolist(),
                      rig_range_mm=float(np.linalg.norm(center-mid)),
                      range_mm=float(np.linalg.norm(center)),volume_cm3=float(np.prod(extent)*.001),
                      xyz=center.tolist(),corners=verts.tolist(),yaw_deg=float(yaw),
                      axes_local=basis.tolist())
        i=len(frames)
        # Calling material_set.exposures once per unchanged run within a slot
        # yields independently sampled noise even when radiance is constant.
        same=i%N and frames[-1]["object"]==body
        key = frames[-1]["noise_key"] if same else int(rng.integers(2**62))
        offset = frames[-1]["draw"]+1 if same else 0
        frames.append(dict(index=i,phase=phase,stop=stop,object=body,noise_key=key,draw=offset))

    for _ in range(lead):
        append("empty")
    for j in range(arrive):
        append("enter",ends[0]+(local-ends[0])*_ease(j,arrive),angles[0])
    for k,duration in enumerate((a,b,c)):
        for _ in range(duration):
            append("still",local,angles[k],k)
        if k<2:
            intervals=(u,v)[k]
            for j in range(intervals):
                yaw=angles[k]+(angles[k+1]-angles[k])*_ease(j,intervals)
                append("turn",local,yaw)
    for j in range(leave):
        append("leave",local+(ends[1]-local)*_ease(j,leave),angles[2])
    for _ in range(tail):
        append("empty")
    return dict(kind=KIND,seed=seed,common=cal,frames=frames)


def commitments(plan):
    # The secret common scene and random noise draw identifiers prevent a
    # public commitment dictionary attack on a small set of candidate angles.
    bound = stamp(dict(kind=KIND,common=plan["common"],seed=plan["seed"]))
    return [stamp(dict(owner=bound,entry=fr)) for fr in plan["frames"]]


def _aperture(points,ref,lenses):
    """Sufficient coverage by projecting one patch per visible plane.

    The right footprint includes the extra neighbouring-disparity columns.
    A half-pixel allowance on L and a full pixel horizontally on R cover
    the conversion to integer image and disparity samples. No image values,
    disparity predictions, recognition logic or fitted box enter this test.
    """
    c=io.optics(ref)
    for eye in lenses:
        uv=eye.native(points[:,:2],points[:,2])
        require(np.min(uv)>=8. and np.min([io.W,io.H]-uv)>=8.
                and np.max(abs(eye.point(uv,points[:,2])-points[:,:2]))<.03,
                "native_aperture")
    normals=points[[1,2,4]]-points[0]
    sizes=np.linalg.norm(normals,axis=1)
    sides=(np.array([[0.,0.,0.],[c["baseline_mm"],0.,0.]])-points[0])@(normals/sizes[:,None]).T
    for j,bit in enumerate((1,2,4)):
        high=bool(np.all(sides[:,j]>sizes[j]))
        require(high or np.all(sides[:,j]<0.),"face_not_visible_in_both_eyes")
        other=[d for d in (1,2,4) if d!=bit]
        i,k=other
        plane=points[np.array([0,i,i+k,k])+(bit if high else 0)]
        for right in (0,1):
            proj=np.vstack([plane,plane.mean(0)])
            xy=(proj[:,:2]-[right*c["baseline_mm"],0.])/proj[:,2,None]
            uv=xy*[c["fx"],c["fy"]]+[c["cx"]-right*c["d_cx"],c["cy"]]
            polygon,mid=uv[:4],uv[-1]
            edge=(np.roll(polygon,-1,axis=0)-polygon)
            normal=edge[:,::-1]*[-1.,1.]
            gap=np.abs(((mid-polygon)*normal).sum(1))
            require(np.all(gap>np.abs(normal)@[7. if right else 5.5,5.5])
                    and min(uv.min(),([io.W,io.H]-uv).min())>=8.,"thin_projected_face")
    disp=c["fx"]*c["baseline_mm"]/points[:,2]+c["d_cx"]
    require(np.min(disp)>=1/64. and np.max(disp)<=6143/64., "outside_d96")


def _outside(body,lenses):
    # Prove both physical ray cones miss the entry and exit. Projecting
    # far outside the physical lens using distortion polynomials is unsafe.
    p=np.asarray(body["corners"])
    y=np.linspace(-.5,io.H-.5,65)
    for eye in lenses:
        rays=np.concatenate([eye.unit_z(np.column_stack([np.full_like(y,x),y]))[:,0]
                             for x in (-.5,io.W-.5)])
        slopes=(p[:,0]-eye.c[0])/(p[:,2]-eye.c[2])
        require(slopes.max()<rays.min()-.02 or slopes.min()>rays.max()+.02,
                "edge_not_empty")


def check(plan,ref):
    lenses=eyes(ref,"fitted")
    frames=plan["frames"]
    common=plan["common"]
    mid=np.array(common["midpoint"])
    rot=np.array(common["rotation"])
    require(plan["kind"]==KIND and len(frames)==COUNT
            and np.allclose(mid,np.mean([e.c for e in lenses],axis=0),atol=1e-9,rtol=0)
            and np.allclose(rot.T@rot,np.eye(3),atol=1e-10)
            and np.linalg.det(rot)>0.,"wrong_station")
    runs=[(pair,list(part)) for pair,part in groupby(frames,lambda f:(f["phase"],f["stop"]))]
    require([k for k,_ in runs]==[("empty",None),("enter",None),("still",0),("turn",None),
            ("still",1),("turn",None),("still",2),("leave",None),("empty",None)],"motion_order")
    n=[len(v) for _,v in runs]
    require(min(n[0],n[8])>=11 and min(n[2],n[4])>=155 and n[6]>=max(n[2],n[4])+12
            and all(35<=k<=42 for k in (n[3],n[5])),"short_stop")
    anchor=[runs[k][1][0]["object"] for k in (2,4,6)]
    L,W,H=anchor[0]["dims"]
    base=anchor[0]["center_local"]
    yaw=np.array([m["yaw_deg"] for m in anchor])
    require(np.min(np.diff(np.sort(abs(yaw))))>18. and np.prod(np.diff(yaw))>0.
            and len(set(np.sign(yaw)))==1 and 1300.<np.linalg.norm(base)<1550.,"wrong_motion")
    old=None
    used=set()
    for i,row in enumerate(frames):
        obj=row["object"]
        same=i%N and frames[i-1]["object"]==obj
        key=row["noise_key"]
        require(row["index"]==i and type(key) is int and 0<=key<2**62 and
                ((same and row["draw"]==frames[i-1]["draw"]+1 and key==frames[i-1]["noise_key"])
                 or (not same and row["draw"]==0 and key not in used)),"noise_or_order")
        used.add(key)
        if row["phase"]=="empty":
            require(obj is None,"contaminated_empty")
            continue
        require(obj is not None and obj["identity"]==0 and not obj["repeated"]
                and obj["dims"]==anchor[0]["dims"],"changed_carton")
        if row["phase"]=="still":
            require(obj==anchor[row["stop"]],"not_stationary")
        elif row["phase"]=="turn":
            require(obj["center_local"]==base,"pivot_changed")
        if old==obj:
            require(row["phase"]=="still","motion_template")
            continue
        xyz=np.asarray(obj["corners"])
        ctr=xyz.mean(0)
        local=(xyz-mid)@rot
        basis=(local[[1,2,4]]-local[0]) / np.array([H,L,W])[:,None]
        require(np.allclose(local.mean(0),obj["center_local"],rtol=0.,atol=1e-8)
                and np.allclose(local[::2,1],common["elevation"],rtol=0.,atol=1e-8)
                and np.allclose(local,obj["center_local"]+(SIGN*[H,L,W])@basis,atol=1e-8,rtol=0.)
                and np.allclose(basis,axes(np.deg2rad(obj["yaw_deg"])),rtol=0.,atol=1e-9)
                and np.allclose(basis,obj["axes_local"],rtol=0.,atol=1e-9)
                and np.allclose(ctr,obj["xyz"],rtol=0.,atol=1e-8)
                and abs(L*W*H*.001-obj["volume_cm3"])<1e-7
                and abs(np.linalg.norm(ctr-mid)-obj["rig_range_mm"])<1e-8
                and abs(np.linalg.norm(ctr)-obj["range_mm"])<1e-8, "incorrect_pose")
        if old:
            require(abs(obj["yaw_deg"]-old["yaw_deg"])<1.1 and
                    np.linalg.norm(ctr-old["xyz"])<190., "discontinuity")
        if row["phase"]=="still":
            _aperture(xyz,ref,lenses)
        old=obj
    _outside(runs[1][1][0]["object"],lenses)
    _outside(runs[7][1][-1]["object"],lenses)
    return True


def fresh(ref):
    output=build(randbits(128),eyes(ref,"fitted"))
    check(output,ref)
    return output


def pictures(plan,ref,slot,*,shape=(720,1280),samples=SAMPLES,sensors=None):
    """Render exactly eleven new independent pairs, with optical cache per pose."""
    require(type(slot) is int and slot in IDS,"invalid_index")
    pair=eyes(ref,"fitted") if sensors is None else sensors
    local=plan["frames"][slot*N:(slot+1)*N]
    for _,group in groupby(local,lambda f:f["noise_key"]):
        rows=list(group)
        require([item["draw"] for item in rows]==list(range(len(rows))) and
                all(item["object"]==rows[0]["object"] for item in rows),"invalid_optical_cache")
        stack=exposures(plan["common"],rows[0],pair,shape=shape,samples=samples)
        yield from islice(stack,len(rows))
