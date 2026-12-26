"""Four independent vetoes after a bounded hole. No socket or camera use."""
from dataclasses import replace
import time
from unittest.mock import patch

from dev_roll import cv2, np, require
from geometry_v11.optics import native
from test_flank import make_controller, offer, keep, sample


def setup():
    driver, ctrl, p, scene = make_controller()
    try:
        offer(driver, ctrl, p, scene)
        require(ctrl.update(*driver.emit(p[8],8))["state"]=="checking", "early")
        keep(ctrl.update(*driver.emit(p[9],9)),driver.ring[-1])
        for i in (10,11,12):
            keep(ctrl.update(*driver.emit(p[i],i)),driver.ring[-1])
        return driver,ctrl,p,scene
    except Exception:
        ctrl.close()
        raise


def fresh(skip):
    driver,ctrl,p,scene = setup()
    try:
        require(ctrl.preview_veto.number == 12,"previous ID")
        for step in range(4):
            i=13+skip+step
            out=ctrl.update(*driver.emit(p[i],i))
            if step<3:
                require(out==dict(state="checking", reason="confirming_facets"), (skip,step,out.get("reason")))
            else:
                keep(out,driver.ring[-1])
        require(ctrl.stats["facets_quarantine"]==ctrl.stats["facets_revalidated"]==1 and
                ctrl.stats["facets_quarantine_votes"]==3 and ctrl.stats["facet_frames"]==5 and
                not ctrl.stats["published"], "no held model")
        # Only one extension per independently established search template.
        out=ctrl.update(*driver.emit(p[i+6],i+6))
        require(ctrl.preview is None and out["state"]!="facets","second extension")
    finally:
        ctrl.close()


def reject(case):
    driver,ctrl,p,scene = setup()
    try:
        if case == "elapsed":
            ctrl.preview_veto=replace(ctrl.preview_veto,time=time.perf_counter()-.26)
        if case == "expired":
            ctrl.preview_id=replace(ctrl.preview_id,submitted=time.perf_counter()-3.75)
        if case == "change":
            # Even a plausible current fit must not bypass the independent veto.
            first=ctrl.preview_veto
            a,b,q,c=first.points
            ctrl.preview_veto=replace(first,points=(255-a,b,q,c))
        if case == "depth":
            first=ctrl.preview_veto
            a,b,q,c=first.points
            ctrl.preview_veto=replace(first,recent=((q,np.zeros_like(c)),)*4)
        if case in ("interrupted","motion","serial","trip"):
            out=ctrl.update(*driver.emit(p[18],18))
            require(out["state"]=="checking" and ctrl.recheck_left==3, "armed")
        k={"interrupted":20,"span":22,"motion":19,"serial":19,"trip":19}.get(case,18)
        image=sample(scene.render(),k,"occlusion") if case=="motion" else p[k]
        kwargs={"skew":1.4} if case=="skew" else {"segment":9} if case=="serial" else {}
        if case=="trip":
            with patch.object(ctrl.preview, "challenge", side_effect=ValueError("broad_motion")):
                output=ctrl.update(*driver.emit(image,k,**kwargs))
        else:
            output=ctrl.update(*driver.emit(image,k,**kwargs))
        require(output["state"] not in ("facets","live") and ctrl.preview is None and
                "facet" not in output and "box" not in output and
                not ctrl.stats["facets_revalidated"], (case,output.get("reason")))
    finally:
        ctrl.close()


if __name__=="__main__":
    cv2.setNumThreads(1)
    require(native.connect(),"native")
    for gap in (4,5,8):
        fresh(gap)
    print("PASS four new exposure checks at 4/5/8, second hole forces cold search")
    for mode in ("elapsed","expired","change","depth","interrupted","motion",
                 "serial","trip","span","skew"):
        reject(mode)
    print("PASS 10 vetoes including clock, motion, interruption, epoch, depth and elapsed time")
