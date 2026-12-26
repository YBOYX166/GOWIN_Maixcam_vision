"""Independent vectorized synthetic OSR3 source, prepared outside all timers.

The production C++ path only decodes. This fixture is never reachable from
the live camera route. Compare every byte to osr3_codec before timing.
"""
import zlib

from dev_roll import np, require
import osr3_codec as fmt
from test_compact import w


def slices(raw):
    """Map two little-endian 36-bit symbols into each nine-byte word."""
    require(type(raw) is bytes and len(raw)==7*fmt.N, "raw image")
    p = np.frombuffer(raw,w.DTYPE)
    q, c = p["disp_q"].astype("u4"), p["conf"].astype("u4")
    axis = (c & 1) != 0
    require(np.all((q<6144)|(q==65535)) and
            np.all(~axis | ((q>0)&(q<6144)&((c&0x52)==0x42))), "E98 source")
    free = ((c>>4)&8) | ((c>>3)&4) | ((c>>2)&3)
    t = np.where(axis,0xe0000|(q<<4)|free,
                 (np.minimum(q,6144)<<7)|(c>>1)).reshape(-1,2)
    a, b = t[:,0], t[:,1]
    raw_pair = np.frombuffer(raw,"u1").reshape(-1,14)
    out = np.empty((fmt.N//2,9),"u1")
    out[:,:2] = raw_pair[:,:2]
    out[:,2] = a
    out[:,3] = a>>8
    out[:,4] = (a>>16) | (raw_pair[:,7]<<4)
    out[:,5] = (raw_pair[:,7]>>4) | (raw_pair[:,8]<<4)
    out[:,6] = (raw_pair[:,8]>>4) | (b<<4)
    out[:,7] = b>>4
    out[:,8] = b>>12
    return out


def datagrams(raw, points, certificate, seq, wire):
    require(len(points) == fmt.XYZ_SIZE and len(certificate)==fmt.CERT.size and wire.epoch==99
            and wire.flags in (14,30), "E99 profile")
    symbols = slices(raw).reshape(-1)
    rows = np.zeros((fmt.COUNT,fmt.LENGTH),"u1")
    rows[:-1,32:128] = np.frombuffer(points,"u1").reshape(fmt.LAST,96)
    rows[-1,32:96] = np.frombuffer(certificate,"u1")
    consumed = fmt.LAST * (fmt.LENGTH-fmt.BODY)
    rows[:-1,fmt.BODY:] = symbols[:consumed].reshape(fmt.LAST,-1)
    rows[-1,fmt.BODY:fmt.BODY+fmt.LAST_PIXELS//2*9] = symbols[consumed:]
    for idx in range(fmt.COUNT):
        last = idx == fmt.LAST
        fmt.HEADER.pack_into(rows,idx*fmt.LENGTH,fmt.MAGIC,seq,idx,fmt.COUNT,
                             fmt.W,fmt.H,wire.calib_id,99,0,zlib.crc32(raw) if last else 0,
                             wire.flags|last,6,9,fmt.VERSION)
    return rows


def run():
    import test_osr3_input as oracle
    geom, grid = oracle.ref.fixture()
    for i,seq in enumerate((10, 0xffffffff)):
        expected, raw, pts, old = oracle.sample(geom,grid,seq,800000 + i*642512)
        got = datagrams(raw,pts,old[-1][32:96],seq,geom.wire)
        require(got.tobytes()==b"".join(expected),"OSR3 encoder drift")
        for q,c in ((0,1),(65535,1),(6144,0),(63,3),(0x8000,0)):
            bad = bytearray(raw)
            bad[4:7] = bytes([q&255,q>>8,c])
            try:
                slices(bytes(bad))
            except ValueError:
                continue
            raise ValueError("invalid E98 word accepted")
    # Ensure the real analysis entry sees identical metadata and bytes, even
    # when packet boundaries differ. The axis flag must agree exactly.
    from exercise_chain import Fixture, rays
    from geometry_v11 import support_profile
    scene = rays.Scene(z=1220.)
    trials = [Fixture(scene, m) for m in ("OSR2","OSR3")]
    for j,phase in enumerate(("place","translate","away","cover","remove","return","bad_eye"),1):
        for e in trials:
            e.send(e.make(j,phase,1 if phase=="translate" else 0))
            require(e.view.dec.validated==j and e.view.ring and e.view.ring[-1]["frame_id"]==j,
                    "current fixture frame was not admitted")
        x,y = (e.view.ring[-1] for e in trials)
        for key in ("certificate","raw","xyz8","crc32","cfg_epoch","calib_id","flags","frac"):
            require(x[key]==y[key], "protocol mismatch: "+key)
        support_profile.verify_support(y["disp_q"],y["conf"])
    print("PASS 2 x 1067 datagrams, 10 malformed words, 7 end-to-end views across OSR2 and OSR3")


if __name__=="__main__":
    run()
