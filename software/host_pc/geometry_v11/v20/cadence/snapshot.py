"""Fixed-stride, current-frame-only CPU handoff. No authority to bind a lens."""
import numpy as np

from .. import wire

SCHEMA="OSV1"
COLS=160
ROWS=90
N=ROWS*COLS
OFFSET=4
STEP=8
Q=0
TRUSTED=2*N
GRAY=3*N
XYZ=4*N
POINT=np.dtype([("mm","<f4",3),("index","<u2"),("gray","u1"),("reserved","u1")])
assert POINT.itemsize==16 and N<65536 and (wire.HEIGHT,wire.WIDTH)==(ROWS*STEP,COLS*STEP)
_U=np.tile(np.arange(OFFSET,wire.WIDTH,STEP,dtype=float),ROWS)
_V=np.repeat(np.arange(OFFSET,wire.HEIGHT,STEP,dtype=float),COLS)
_U.flags.writeable=_V.flags.writeable=False


def _project(q,mask,gray,cam):
    """Selection only. No interpolated coordinates or data-dependent stride."""
    raw=q.astype(np.float64)/64.
    d=raw-cam["d_cx"]
    # In addition to the independent hardware mask, require positive
    # corrected parallax and an 11x11 aperture in both rectified images.
    indices=np.flatnonzero(mask & (q>0) & (q<6144) & (d>0.)
                          & (_U-raw>=5.) & (_U<=wire.WIDTH-6.)
                          & (_V>=5.) & (_V<=wire.HEIGHT-6.))
    if not len(indices):
        return b""
    out=np.zeros(len(indices),dtype=POINT)
    out["index"]=indices
    out["gray"]=gray[indices]
    with np.errstate(over="ignore",divide="ignore",invalid="ignore"):
        z=cam["fx"]*cam["baseline_mm"]/d[indices]
        out["mm"][:,0]=(_U[indices]-cam["cx"])*z/cam["fx"]
        out["mm"][:,1]=(_V[indices]-cam["cy"])*z/cam["fy"]
        out["mm"][:,2]=z
    if not np.isfinite(out["mm"]).all() or not (out["mm"][:,2]>0.).all():
        raise ValueError("invalid_projected_range")
    return out.tobytes()


def _encode(frame,cam):
    # Call only after profile, CRC, phase and exposure-clock verification.
    # A diagnostic preview passes None and cannot supply XYZ.
    if type(frame) is not wire.Frame or frame.full:
        raise ValueError("live_frame_required")
    arrays=frame.q,frame.trusted,frame.preview
    if any(a.flags.writeable or a.shape!=(wire.HEIGHT,wire.WIDTH) or a.dtype!=dt
           for a,dt in zip(arrays, (np.dtype("<u2"),np.bool_,np.uint8),strict=True)):
        raise ValueError("immutable_live_planes")
    q,mask,gray=(a[OFFSET::STEP,OFFSET::STEP].ravel() for a in arrays)
    points=_project(q,mask,gray,cam) if cam is not None else b""
    return b"".join((q.tobytes(),mask.tobytes(),gray.tobytes(),points))


def _layout(payload):
    count=(len(payload)-XYZ)//POINT.itemsize if payload else 0
    return dict(schema=SCHEMA,cols=COLS,rows=ROWS,step=STEP,offset=OFFSET,
                q6_offset=Q,trusted_offset=TRUSTED,gray_offset=GRAY,point_offset=XYZ,
                point_stride=POINT.itemsize,point_count=count,nbytes=len(payload))


def unpack(header,body):
    """Read-only views of one in-process snapshot. Never a measurement input."""
    if (not isinstance(header,dict) or type(body) is not bytes or not header.get("available")
            or header.get("payload_crc32")!=wire.crc32(body)):
        raise ValueError("missing_snapshot")
    n,rest=divmod(len(body)-XYZ,POINT.itemsize)
    if (not 0<=n<=N or rest or header.get("layout")!=_layout(body) or
        n and header.get("calibrated") is not True):
        raise ValueError("snapshot_layout")
    shape=ROWS,COLS
    q=np.frombuffer(body,"<u2",N,Q).reshape(shape)
    mask=np.frombuffer(body,"u1",N,TRUSTED).reshape(shape)
    gray=np.frombuffer(body,"u1",N,GRAY).reshape(shape)
    pts=np.frombuffer(body,POINT,n,XYZ)
    i=pts["index"]
    if (np.any((q>=6144)&(q!=65535)) or np.any(mask>1) or np.any(gray%17)
        or np.any(mask.astype(bool)&((q==0)|(q==65535)))
        or np.any(i>=N) or np.any(i[1:]<=i[:-1]) or np.any(pts["reserved"])
        or not np.isfinite(pts["mm"]).all() or np.any(pts["mm"][:,2]<=0.)
        or np.any(pts["gray"]!=gray.ravel()[i]) or not np.all(mask.ravel()[i])):
        raise ValueError("snapshot_content")
    return q,mask.view("?"),gray,pts
