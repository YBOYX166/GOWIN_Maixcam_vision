"""Cost probe with four shifted analytic templates. Not an FPS gate."""
from pathlib import Path
import json
import sys
from time import perf_counter as clock, sleep

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/"viewer"),str(HERE.parent)]
from test_screen import Latest,browser,scene,emission,code,np
from geometry_v11.v20.smooth import SmoothLatest


def run(screen,n):
    # Cover all confidence states and both high Q6 codes.
    raw=scene()
    templates=[raw]
    for j in range(1,4):
        f={k:(np.roll(a,j,axis=1) if a is not None else a) for k,a in raw.items()}
        for a in f.values():
            if a is not None:
                a.flags.writeable=False
        templates.append(f)
    period=3024*750/94_400_000
    with screen as server, browser(server) as read:
        due=clock()
        for i in range(1,n+1):
            if due>clock():
                sleep(max(0.,due-clock()))
            due=clock()+period
            server.simulation(emission(templates[i%4],i),True)
        end=clock()+.4
        while clock()<end and (not server.records or server.records[-1]["seq"]!=n):
            sleep(.002)
        sample=json.loads(read("sample"))
        if sample[0]!=f"#{n}" or sample[1]!=code(templates[n%4],False):
            raise ValueError(("stale_or_wrong_pixel",sample))
    items=[r for r in screen.records if r["status"]=="draw"]
    def values(k):
        return np.array([r[k] for r in items])
    done,begin,end,call,read,sent=[values(k) for k in
        ("ack","complete","browser_done","browser_call","browser_read","sent")]
    def stats(q):
        return np.round(np.percentile(q,[50,95,99,100]),3).tolist()
    return dict(templates=len(templates),requested=n,drawn=len(items),pixel=sample[1],
        inter_ack=stats(np.diff(done)*1000),latency=stats((done-begin)*1000),
        transport=stats((done-sent)*1000-(end-read)),draw=stats(end-call),raf=stats(call-read))


if __name__=="__main__":
    for sink in (Latest,SmoothLatest):
        print(sink.__name__,run(sink(synthetic=True,audit=True),170),flush=True)
