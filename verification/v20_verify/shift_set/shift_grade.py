"""Verify frozen optical/RTL provenance, then assess one moving carton by pose."""
from argparse import ArgumentParser
from pathlib import Path
import shift_reader as public
from shift_reader import io, ROOT, HERE, np, read, write, require, digest, text
from geometry_v11.v20 import turnset, upright

THRESHOLD = 2.0  # Strict existing 2 m standard, including volume and range.


def geometry(model,cam):
    if model is None:
        return None
    require(type(model) is dict and model.get("accuracy_verified", False) is False, "bad_model")
    got = io.hd_probe.geometry(model, cam)
    for key in ("dims","xyz","corners","volume_cm3","range_mm","rig_range_mm","left","right"):
        # Explicit dimensions and range required. Optional projections and
        # scalar left range, if provided, must agree with the same corners.
        if key in ("left","right","range_mm") and key not in model:
            continue
        a,b = np.asarray(model[key],dtype=float), np.asarray(got[key],dtype=float)
        require(a.shape == b.shape and np.allclose(a,b,atol=1.e-5,rtol=1.e-8),
                "geometry_claim_mismatch")
    return got


def checked(result,cam):
    require(type(result.get("accepted")) is bool and len(result["seeds"]) == 3
            and result.get("diagnostic_only") is True and result.get("accuracy_verified") is False,
            "not_diagnostic_or_partial")
    if not result["accepted"]:
        require("views" not in result,"refused_view_leak")
        return [None]*3
    require(len(result["views"]) == 3 and len(result["detail"]["print_check"]) >= 4,
            "incomplete_independent_evidence")
    boxes = [geometry(model,cam) for model in result["views"]]
    require(all(boxes) and all(np.allclose(box["dims"], boxes[0]["dims"], atol=1e-5, rtol=1e-8)
                                for box in boxes), "not_one_body")
    # A new 3-D centre per visit is expected. A fixed-centre control remains
    # scoreable and cannot pass all ranges by scene construction.
    return boxes


def compare(truth,model):
    if model is None:
        return dict(found=False,three=False,range_ok=False,five=False)
    def values(obj):
        return np.asarray([*obj["dims"],obj["volume_cm3"],obj["rig_range_mm"]],float)
    errors = np.abs(values(model)/values(truth)-1)*100.
    return dict(found=True,errors_pct=errors.tolist(),
                center_error_mm=float(np.linalg.norm(np.subtract(model["xyz"],truth["xyz"]))),
                three=bool(np.max(errors[:3])<THRESHOLD),range_ok=bool(errors[4]<THRESHOLD),
                five=bool(np.max(errors)<THRESHOLD))


def versions(row):
    files=row["versions"]
    require(len(files)>3 and all(f"verification/v20_verify/shift_set/{name}.py" in files
            for name in ("shift_grade","shift_reader","shift_predict")), "unversioned_prediction")
    found=False
    for key,h in files.items():
        path=ROOT/key
        require(path.resolve()==path and path.suffix==".py"
                and (path.is_relative_to(ROOT/"software/host_pc") or path.parent==HERE)
                and digest(path)==h,"changed_estimator")
        module="software/host_pc/geometry_v11/v20/"+row["estimator"].replace(".","/")
        found|=key in (module+".py",module+"/__init__.py")
    require(found,"missing_estimator")


def observations(row):
    require(len(row["poses"])==len(row["empty"])==1 and len(row["slots"])==4,"partial_prediction")
    result=row["poses"][0]
    cam=row["cam"]
    joint=checked(result,cam)
    single=[geometry(x["model"],cam) for x in result["seeds"]]
    strict = all(joint)
    for i,slot,calib,tag in public.load(row["suite"],row["source"]):
        require(tag==row["slots"][i] and calib==cam,"different_frame_order_or_camera")
        if i<3 and joint[i] is not None:
            # Each of three untouched follow-ups must support THIS pose.
            if row["api"]=="ground" or row["estimator"]=="upright":
                support=upright.verify(result["views"][i],cam,slot)
                require(support==result["detail"]["windows"][i],"window_mismatch")
                strict = strict and support["legacy_ok"] and upright.verify(
                    result["seeds"][i]["model"],cam,slot)["legacy_ok"]
            else:
                turnset.check(slot,result["views"][i],cam)
    return single,joint,row["empty"][0]["model"] is not None,strict


def grade(output,seal):
    file=public.dest(output)/"triad.json"
    target=file.with_name("shift_grade.json")
    require(not target.exists() and digest(file)==seal,"new_score_and_frozen_estimate_required")
    row=read(file)
    require(row["synthetic"] is True and row["physical"] is False and row["blind"] is False,
            "not_synthetic_development")
    versions(row)
    suite=row["suite"]
    start,receipt=public.receipt(suite,row["source"])
    require(row["cam"]==start["cam"] and row["initial"]==receipt["initial"]
            and row["slots"]==receipt["slots"],"changed_suite")
    single,joint,empty,strict=observations(row)
    require(digest(file)==seal,"prediction_changed")
    # The private recipe is opened only after the above public checks.
    from shift_stage import private_plan
    folder,_,ref,proof=public.validate(suite)
    require(proof==start,"changed_instrument")
    plan=private_plan(folder,ref,start)
    require(plan["tier"]==2000,"distance_tier")
    targets=[e["object"] for e in plan["slots"][:3]]
    a=[compare(o,m) for o,m in zip(targets,single,strict=True)]
    b=[compare(o,m) for o,m in zip(targets,joint,strict=True)]
    passed=all(q["five"] for q in b) and not empty
    result=dict(source=seal, suite=suite, inputs=row["source"], diagnostic_only=True,
                grader=digest(HERE/"shift_grade.py"),truth_commit=start["schedule_commit"],
                tier=2000,limit_pct=THRESHOLD,order=["L","W","H","V","rig_range"],
                single=a,joint=b,false_empty=empty,joint_pass=passed,original_q6=bool(strict),
                original_pass=bool(passed and strict),
                reason=row["poses"][0]["reason"],reference_only=row["api"]=="pivot-control")
    require(digest(file)==seal and public.receipt(suite,row["source"])==(start,receipt),
            "receipt_changed")
    write(target,text(result))
    for key in ("single","joint"):
        print(key,"three/range/five of 3",*[sum(r[k] for r in result[key])
              for k in ("three","range_ok","five")])
    print("empty false detection",empty,"all passed",passed,"GRADE",digest(target))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("output")
    p.add_argument("seal")
    grade(**vars(p.parse_args()))
