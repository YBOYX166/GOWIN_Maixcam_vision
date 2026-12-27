"""Post-seal development comparison. No scores used by the measurement path."""
from argparse import ArgumentParser
from collections import Counter
import json
from anchor_trials import (METHODS,ORDER,PRIOR,room,isolated,priors,sources,mobile,
                           hd,io,SUITES,digest,require)
from native_limits import np


def verify(folder,h):
    isolated()
    room()
    p=folder/"anchor.json"
    require(digest(p)==h and p.stat().st_size < 2**21,"seal")
    packet=json.loads(p.read_bytes())
    require(packet["synthetic"] and not any(packet[k] for k in
            ("physical","blind","metric_authorized")) and packet["prior"]==PRIOR
            and tuple(packet["methods"])==METHODS and packet["code"]==sources(),
            "invalid_source")
    data=priors(packet["code"])
    require([(r["suite"],r["index"]) for r in packet["trials"]]==ORDER,"missing_record")
    for row in packet["trials"]:
        camera=data[row["suite"],row["index"]][1]
        require(set(row["detail"])==set(METHODS),"missing_branch")
        require(set(row["coverage"])=={"original","normalized_native"},"missing_diagnostic")
        for audit in row["coverage"].values():
            require(audit["diagnostic_only"] and not any(audit[k] for k in
                    ("accepted","identity_verified","metric_authorized")), "released_audit")
            for visit in audit.get("visits",[]):
                band=np.array([visit[k] for k in ("original","lines","still","both")])
                require(band.shape==(4,6) and np.all(np.diff(band,axis=0)<=1.e-9),
                        "non_nested_proof")
                for wall in visit["early"]+visit["late"]:
                    require(wall["matched"]["n"]==wall["in_budget"]+wall["conflict"]
                            and wall["geometric"]["n"]>=wall["trusted"]["n"]>=wall["matched"]["n"],
                            "dropped_points")
        for item in row["detail"].values():
            check=item["check"]
            require(check["diagnostic_only"] and not any(check[k] for k in
                    ("accepted","identity_verified","metric_authorized"))
                    and len(item["estimates"])==3,"overclaim")
            for v in item["estimates"]:
                model=v["model"]
                if model is None:
                    require(v["info"].get("reason") and not v["recheck"]["strict"],"missing_state")
                else:
                    shape=io.hd_probe.geometry(model,camera)
                    require(model["accuracy_verified"] is False and
                            all(np.allclose(shape[k],model[k]) for k in
                                ("dims","xyz","volume_cm3","rig_range_mm","corners")),"geometry")
                    require(len(v["recheck"]["frames"])==3,"no_holdout")
    require(digest(p)==h,"source_changed")
    isolated()
    return packet["trials"],data


def grade(name,h):
    folder=mobile.dest(name)
    trials,data=verify(folder,h)
    import assess
    import material_grade
    import shift_grade
    plans={k:assess.schedule(k) for k in SUITES}
    output={}
    for method in ("initial", *METHODS):
        errors=[]
        good3=good5=eligible=matched=changed=total=lack=0
        denials=Counter()
        reasons=Counter()
        for row in trials:
            suite,idx=row["suite"],row["index"]
            labels=plans[suite]
            _,camera,seeds=data[suite,idx]
            target=[v["object"] for v in labels["slots"][idx*4:idx*4+4]]
            require(target[3] is None and all(target[:3]),"target")
            same=suite=="shift_walk" or len({v["identity"] for v in target[:3]})==1
            threshold={2000:2.,3000:3.}[labels["tier"]]
            if method=="initial":
                estimates=[dict(model=m) for m in seeds]
            else:
                sub=row["detail"][method]
                estimates=sub["estimates"]
                reason=sub["check"]["reason"]
                denials[reason]+=1
                if reason=="compatible_only":
                    matched+=int(same)
                    changed+=int(not same)
            # The 21 independent single-pose estimates include every switch
            # exposure, with its OWN geometry. Never grade a common switched box.
            for truth,v in zip(target[:3],estimates,strict=True):
                total+=1
                if v["model"] is None:
                    reasons[v.get("info",{}).get("reason","missing")]+=1
                    lack+=1
                    continue
                g=shift_grade.geometry(v["model"],camera)
                if suite=="shift_walk":
                    err=shift_grade.compare(truth,g)["errors_pct"]
                else:
                    err=material_grade.compare(truth,g,threshold)["errors"]
                require(len(err)==5 and min(err)>=0.,"geometry_error")
                errors.append(err)
                good3+=int(max(err[:3])<threshold)
                good5+=int(max(err)<threshold)
                if method!="initial":
                    eligible+=int(v["recheck"]["strict"])
        require(total==21 and len(errors)+lack==total,"denominator")
        summary=dict(n=total,count=len(errors),three=good3,five=good5,
                     median=np.round(np.median(errors,axis=0),4).tolist() if errors else None,
                     failures=dict(reasons))
        if method!="initial":
            summary.update(consistent=matched,compatible_swaps=changed,verdicts=dict(denials),
                           held_q6=eligible)
        output[method]=summary
        print(method,json.dumps(summary))
    require(h==digest(folder/"anchor.json"),"changed")
    out=folder/"scores.json"
    with out.open("xb") as f:
        f.write(io.text(hd._plain(dict(input=h,aggregate=output,synthetic=True,
                             metric_authorized=False,blind=False))).encode("utf8"))
    print("anchor_score",digest(out))


def main(argv=None):
    p=ArgumentParser()
    p.add_argument("name")
    p.add_argument("seal")
    args=p.parse_args(argv)
    return grade(args.name,args.seal)


if __name__=="__main__":
    main()
