"""E97 development only. Report counts, never descriptor data or camera images."""
from pathlib import Path
import itertools
import sys
import time
import gc
import psutil

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"triad"))
import triangulate as prior
from observations import samples,ungraded,memory
import landmarks as lm

np,cv2,need = prior.d.np,prior.d.cv2,prior.d.require


def room():
    m = psutil.Process().memory_info()
    peak = getattr(m,"peak_wset",m.rss)/1048576.
    available = memory()
    if 2.35 < available <= 2.5 and peak < 215:
        # No fresh allocations while the free-page count is near its waterline.
        gc.collect()
        until = time.monotonic()+4.
        while 2.35 < available <= 2.5 and time.monotonic() < until:
            time.sleep(.25)
            available = memory()
    need(available>2.5 and peak<215,f"postpone_low_ram available_GiB={available:.2f} peak_MiB={peak:.1f}")
    return round(peak,2)


def prepare():
    cv2.setNumThreads(1)
    cv2.setRNGSeed(1703)
    need(ungraded(),"labels_loaded")
    models,_,camera = prior.info.previous(*prior.PREVIOUS)
    found = {}
    for k,frames,cam in samples():
        room()
        need(k in models and k not in found and cam==camera and ungraded(),"other_exposure")
        m = models[k]
        if "dims" in m:
            geometry = prior.measure.geometry(m["dims"],m["corners"],cam,m["xyz"])
        else:
            geometry = {}
        found[k] = tuple(lm.extract(part,geometry,cam) for part in (frames[:4],frames[4:]))
        del frames
    need(len(found)==27 and set(found)==set(models) and ungraded(),"wrong_roster")
    return found,camera


def report(features):
    rows = []
    for a,b in itertools.combinations(features.values(),2):
        x = lm.matches(a[0],b[0])
        late = lm.matches(a[1],b[1])
        n = len(x)
        delta = np.linalg.norm(x[:,0,0]-x[:,1,0],axis=1)
        bins = min(lm.quadrants(p) for p in (x[:,0,0],x[:,1,0]))
        rows.append((n,len(late),bins,np.median(delta) if n else 0.))
    room()
    data = np.asarray(rows)
    print("stereo pairs early/late p0,25,50,75,100", np.percentile(
          [[len(x.xy) for x in y] for y in features.values()],[0,25,50,75,100],axis=0).tolist())
    print("four-eye cycles early/late / 80px cells max", data[:,:3].max(0).tolist())
    for c in (6,12,18,24,32):
        at = (data[:,0]>=c)&(data[:,1]>=c)
        print(c,"eligible",int(at.sum()),"motion>2px",int((at&(data[:,3]>2.)).sum()),
              "spread+motion",int((at&(data[:,3]>2.)&(data[:,2]>=6)).sum()))
    print("peak MiB",room())


if __name__=="__main__":
    report(prepare()[0])
