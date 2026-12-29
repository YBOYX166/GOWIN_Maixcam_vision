"""One-frame-ahead comparison on matched sensor rays, always score all errors.

The depth preview uses no truth. Group roles are opened only in the
standalone grade process, after checking the original seal and the roster.
"""
from static_fit import (Path,ArgumentParser,Counter,HERE,ROOT,budget,detect,emit,json,
                        need,np,path,perf_counter,roster,sha256,versions,wire)
from geometry_v11.v20.live_relief import indoor,temporal
from summary import split


def hashes():
    files=(Path(__file__).resolve(),Path(indoor.__file__),Path(temporal.__file__),
           Path(indoor.field_support.__file__))
    return dict(versions(),**{p.relative_to(ROOT).as_posix():sha256(p.read_bytes()).hexdigest()
                              for p in files})


def attempt(frames,cam):
    try:
        if frames[0].shape==(480,640):
            shape=indoor.fit(frames[:3],cam)
        else:
            shape=detect(frames[0],cam)
            for f in frames[1:3]:
                shape.confirm(f["disp_q"],f["conf"])
    except (ValueError,FloatingPointError,np.linalg.LinAlgError) as e:
        return dict(reason=str(e)[:60])
    values=[temporal.sample(f["disp_q"],f["conf"],shape.x,shape.y) for f in frames]
    errors,points=[],[]
    open_ = True
    for j,d in enumerate(values[2:-1],2):
        before=values[j-2:j]
        if open_:
            try:
                shape.confirm(frames[j]["disp_q"],frames[j]["conf"])
                preview=temporal.measured(shape,before,d)
                points.append(len(preview["q6"]))
            except ValueError:
                open_=False
        # Evaluate every shared trusted ray, even if the drawing omitted
        # that ray or withdrew the patch. The next frame cannot select it.
        m=temporal.observed(*before,d)
        target=values[j+1]
        mask=m.ok & target.ok
        pred=np.stack([d.q/64.,m.q/64.,shape.estimated])
        errors.append(abs(pred[:,mask]-target.q[mask]/64.))
    e=np.concatenate(errors,axis=1)
    if e.shape[1]<24 or not points:
        return dict(reason="unconfirmed",attempted=True,drawn=bool(points))
    return dict(reason="ok",planes=len(shape.groups),samples=e.shape[1],
                frames=len(errors),visible=len(points),vertices=int(np.median(points)),
                mae_px=e.mean(axis=1).tolist(),p90_px=np.percentile(e,90,axis=1).tolist())


def run(name,out):
    need(not out.exists(),"exists")
    fixed=hashes()
    rows={}
    for k,frames,c in roster(name):
        budget()
        need(k not in rows and len(frames)==(8 if name=="e97" else 11),"short_or_duplicate")
        started=perf_counter()
        rows[k]=attempt(frames,c)
        rows[k]["elapsed_ms"]=1000*(perf_counter()-started)
        del frames
    need(hashes()==fixed and len(rows)==(27 if name=="e97" else 28),"changed")
    print(name,Counter(r["reason"] for r in rows.values()))
    emit(out,dict(suite=name,authority=False,versions=fixed,rows=rows))


def grade(name,out,seal):
    body=out.read_bytes()
    need(sha256(body).hexdigest()==seal,"bad_digest")
    p=json.loads(body)
    need(p["suite"]==name and p["versions"]==hashes() and p["authority"] is False,"sources")
    rows=p["rows"]
    empty=split(name,rows)
    need(len(empty)==(6 if name=="e97" else 7),"empty")
    ok=[r for k,r in rows.items() if k not in empty and r["reason"]=="ok"]
    result=dict(objects=len(rows)-len(empty),returned=len(ok),
                complete=sum(r["frames"]==r["visible"] for r in ok),
                empty=len(empty),false=sum(rows[k]["reason"]=="ok" or rows[k].get("drawn",False)
                        for k in empty),planes=dict(Counter(r["planes"] for r in ok)),
                median_points=int(np.median([r["vertices"] for r in ok])) if ok else None,
                median_ms=round(float(np.median([r["elapsed_ms"] for r in rows.values()])),2))
    if ok:
        for field in ("mae_px","p90_px"):
            a=np.asarray([r[field] for r in ok])
            result[field]=dict(medians=np.median(a,axis=0).round(6).tolist(),
                               temporal_wins=int((a[:,1]<a[:,0]).sum()),
                               plane_wins=int((a[:,2]<a[:,0]).sum()))
    print(json.dumps(result))
    need(hashes()==p["versions"] and sha256(out.read_bytes()).hexdigest()==seal,"changed")
    emit(out.with_suffix(".score.json"),dict(suite=name,summary=result,source=seal,
                                             authority=False))


if __name__=="__main__":
    args=ArgumentParser()
    args.add_argument("suite",choices=("e97","hd"))
    args.add_argument("number")
    args.add_argument("--score")
    a=args.parse_args()
    budget()
    f=path(a.suite,a.number).with_suffix(".surface.json")
    if a.score:
        grade(a.suite,f,a.score)
    else:
        run(a.suite,f)
