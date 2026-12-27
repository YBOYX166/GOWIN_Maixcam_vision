"""Analytic controls for two radiometric probes. No replay or hardware."""
import dev_roll as d
import duel_e as e
import duel_r as r

np = d.np


def check():
    rng = np.random.default_rng(147)
    for z in (500.,1200.,2600.):
        p = rng.normal(size=(20,3))*50.+[0.,0.,z]
        n = np.array([.8,-.6])
        outward = np.array([.48,-.64,.6])
        cam = dict(fx=622.,fy=611.,cx=318.,cy=244.,d_cx=.25,baseline_mm=30.4)
        for step in (-2.,1.,3.):
            q = p+step*outward
            a,b = (e.lines.projection(x,cam) for x in (p,q))
            for eye in (0,1):
                off = (b[eye]-a[eye])@n
                recovered,rate = e.bound(a[eye],p,cam,n,off,outward,eye)
                d.require(np.all(rate>0) and np.allclose(recovered,step), "tangent inverse")
    grid = np.linspace(-3.,3.,51)
    w = r.ndtr((grid[:,None]-r.T[None])/.85)
    bg = np.full(w.shape,128.)
    for sign in (-1,1):
        m,g,s = r.profile((128.+sign*45)*w+(bg-4)*(1-w),bg,2.)
        d.require(g.all() and np.all(s==sign) and np.max(abs(m-grid))<.01, "reflected step")
    d.require(not r.profile(bg,bg,2.)[1].any(), "blank edge")
    for jump in (-60.,60.):
        step = (128.+jump*r.ndtr((e.S-1.15)/.9))
        strip = np.tile(step,(4,24,1))
        moves,valid = e.transitions(strip)
        d.require(valid.all() and np.max(abs(moves-1.15))<.07,"protrusion")
        strip[-1] = 128.
        d.require(not e.transitions(strip)[1].any(),"unsupported arc")
    print("PASS stereo tangent inverse, local shadow, flat background and unsustained arc")


if __name__ == "__main__":
    check()
