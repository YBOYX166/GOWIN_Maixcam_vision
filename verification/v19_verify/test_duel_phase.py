"""Synthetic signs, zero signal and a complete rigid solve. No camera I/O."""
import dev_roll as d
from dev_roll import np, require
import duel_phase as ph


def texture(x,y):
    return 110.+35.*np.cos(.9*x+.4*y)+22.*np.sin(.7*y-.42*x)+42.*np.exp(-.21*((x-2.)**2+(y-2.)**2))


def test():
    a=texture(ph.U,ph.V)
    for dx,dy in ((.16,-.08),(-.21,.1),(0.,0.)):
        b=texture(ph.U+dx,ph.V+dy)
        angle,g,w=ph.phase(a[None],1.16*b[None]+14.)
        J=g[0].T*w[0]
        delta=np.linalg.solve(J@g[0],J@angle[0])
        require(np.allclose(delta,[dx,dy],atol=.001),"shift or radiometric invariance")
    z=np.zeros_like(a)[None]
    require(not ph.phase(z,z)[2].any() and not ph.phase(z,a[None])[2].any(), "false texture")
    print("PASS opposite subpixel shifts, per-eye offset and contrast, uniform and one-eyed rejection")


def model():
    import duel_run as trial
    from precision_scenes import CAM,Scene,frames
    raw=list(frames(Scene(1000, "print", 32, "regular", 790033)))
    require(trial.native.connect(),"missing native kernel")
    seed,base,shape=trial.anchors(raw,CAM)
    require("dims" in shape,"invalid fixture")
    mapping=np.arange(480*640,dtype='u4').reshape(480,640)<<8
    maps=np.stack([mapping,mapping],-1)
    maps.flags.writeable=False
    out,info=ph.solve(raw,CAM,maps,seed,base)
    require("coherent_cells" in info,"phase not evaluated")
    require("dims" not in out or (not out["accuracy_verified"] and
            np.allclose(out["dims"],[315.,137.,166.],rtol=.05)), "unsupported installation")
    blank=[f.copy() for f in raw]
    for f in blank:
        f["raw_right"][:]=0
    reject,extra=ph.solve(blank,CAM,maps,seed,base)
    require(reject.get("reason")=="texture_unavailable", "frozen right eye")
    print("PASS rigid solve and no right texture",out.get("reason","updated"),info["coherent_cells"])


if __name__=="__main__":
    test()
    model()
