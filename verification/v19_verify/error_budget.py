"""Read-only post-seal E97 error accounting. Standard library only.

Reads only signed development scores and the existing reference/cone audits.
Prints anonymous residuals and necessary conditions, not fitted corrections.
No camera, archive, raw labels, original images, model or station imports.
See docs/V19_ERROR_BUDGET.md for interpretation and the four receipt types.
"""
import argparse
from collections import Counter
from hashlib import sha256
from math import acos, cos, degrees, isclose, isfinite, radians, sin, sqrt
import json
from pathlib import Path
import re
from statistics import median


TYPES = dict(precision_scores="precision_development_score", axis_scores="axis_scores",
             refcheck_score="post_seal_reference_audit", refcheck_cone="post_seal_ground_cone")


def require(ok, why):
    if not ok:
        raise ValueError(why)


def scope(data, kind):
    require(data.get("type") == TYPES[kind] and data.get("development_only") is True and
            data.get("blind") is False, "wrong scope")
    if kind.startswith("refcheck"):
        require(data.get("hardware") is False and data.get("deployable") is False
                and data.get("new_labels") is False, "not a post-seal audit")
    else:
        require(data.get("board") is False and data.get("accuracy_verified") is False,
                "not a development score")


def receipt(kind, name):
    require(kind in TYPES and re.fullmatch(kind+r"_[0-9]{8}_[0-9]{6}_[0-9]{6}\.json",name),
            "expected a development score basename")
    root = Path(__file__).resolve().parents[2]/".sim_out"/"v19"
    p = root/name
    seal = p.with_suffix(".sha256")
    require(all(x.resolve(strict=True)==x for x in (p,seal)), "redirected receipt")
    raw = p.read_bytes()
    digest = sha256(raw).hexdigest()
    require(digest == seal.read_text(encoding="ascii").strip(), "score digest mismatch")
    data = json.loads(raw)
    scope(data,kind)
    return data,digest


def common_window(signed, limit):
    """Necessary and sufficient interval for a hypothetical isotropic resizing."""
    require(3<=len(signed)<=5 and 0.<limit<100. and
            all(isfinite(x) and x>-100. for x in signed), "invalid percent")
    t = limit/100.
    dims = [((1.-t)/(1.+e/100.),(1.+t)/(1.+e/100.)) for e in signed]
    if len(signed)>3:
        dims[3] = tuple(q**(1./3.) for q in dims[3])
    return max(a for a,_ in dims),min(b for _,b in dims)


def scale_ceiling(windows):
    """Maximum number of strictly overlapping windows. Never return a scale."""
    active = best = possible = 0
    events = []
    for a,b in windows:
        if b-a>1e-12:
            possible += 1
            events.extend(((a+5e-13,1),(b-5e-13,-1)))
    for _,v in sorted(events):
        active += v
        best = max(best,active)
    return dict(one_shared=best,separate_per_scene=possible)


def axes(signed, limit):
    common_window(signed,limit)
    r = [1.+e/100. for e in signed[:3]]
    low,high = min(r),max(r)
    t = limit/100.
    failed = "".join(k for k,e in zip("LWH",signed[:3]) if abs(e)>=limit)
    # No transform is applied. Condition number is a necessary lower bound
    # for a single anisotropic linear remap of the fixed three edge vectors.
    change = [100.*((1.+(t if v>1. else -t))/v-1.) if abs(error)>=limit else 0.
              for v,error in zip(r,signed[:3])]
    return dict(failed=failed, minimum_change_pct=change,
                best_scale_worst_pct=100.*(high-low)/(high+low),
                min_condition=max(1., high*(1.-t)/(low*(1.+t))))


def local_bound(auto):
    ratio = [1.+e/100. for e in auto[:3]]
    return 100.*max(0.,max(ratio)/1.08-1.,1.-min(ratio)*1.08)


def orientation(high_pct,limit):
    """Minimum change in reference direction for projection alone to suffice."""
    if high_pct<=limit:
        return 0.
    return degrees(acos((100.+limit)/(100.+high_pct)))


def focal_limit(high_pct,limit,max_angle):
    """Upper feasible fx'/fx for co-scaling fx,fy, other parameters fixed."""
    require(0.<=max_angle<=90., "invalid tilt bound")
    if high_pct<=limit:
        return 1.
    c = cos(radians(max_angle))
    target = (100.+limit)/(100.+high_pct)
    if c>=target:
        return None
    return sqrt((target**2-c*c)/(1.-c*c))


def disparity_bound(z,radius,height,angle,fb,bias):
    """Conservative upper bound on shortening of a frozen vertical midline.

    For P' = P / (1+k Pz), k=delta/(fx*B), let C have depth z and norm
    <= radius. The original endpoints are C +/- height*e/2 with unit e.
    The exact ratio has numerator norm((1+k*z)*e-k*C*ez), denominator
    (1+k*z)^2-(k*height*ez/2)^2. Bound both signs of a common bias.
    """
    require(0.<z<=radius and height>0 and fb>0 and bias>=0 and 0<=angle<=90.,
            "invalid geometry")
    t = bias/fb
    require(t*(z+height/2.)<1., "possible singularity")
    lower = 1./(1.+t*z)-t*radius*sin(radians(angle))/(1.-t*z)**2
    return 100.*(1.-max(0.,lower))


def score_rows(pack):
    rows = pack["rows"]
    require(Counter(r["role"] for r in rows)=={"measured":10,"earlier":11,"empty":6}
            and len({r["source"] for r in rows})==27,"incomplete development pack")
    return {r["source"]:r for r in rows}


def signed(row, key):
    info = row[key]
    vec = info.get("signed_pct")
    if vec is None:
        require("reason" in info and not info.get("pass_sides"), "missing decision")
        return None
    require(len(vec)>=3 and all(isclose(abs(a),b,abs_tol=1.e-7) for a,b in
                                zip(vec,info["rel_pct"],strict=True)), "score mismatch")
    if len(vec)>=4:
        l,w,h,v = vec[:4]
        require(isclose((1.+l/100.)*(1.+w/100.)*(1.+h/100.),1.+v/100.,
                        abs_tol=1e-5),"inconsistent volume")
    return vec


def totals(rows, limits):
    decisions,windows = [],[]
    reachable = 0
    for row in rows:
        vec = signed(row,"refine")
        if vec is None:
            continue
        limit = limits[row["tier"]]
        failure = axes(vec,limit)["failed"]
        require((not failure)==row["refine"]["pass_sides"], "side decision mismatch")
        decisions.append(failure)
        auto = signed(row,"auto")
        reachable += int(auto is not None and local_bound(auto)<limit)
        windows.append((vec,limit))
    result = dict(n=len(rows),refused=len(rows)-len(decisions),
                  failed_axis_sets=dict(Counter(s or "pass" for s in decisions)),
                  hypothetical_axes={a:sum(set(s)<=set(a) for s in decisions)
                                     for a in ("L","W","H","LW","LH","WH")},
                  local_ceiling=reachable)
    for k,name in ((3,"LWH"),(4,"LWHV"),(5,"LWHVR")):
        if windows and all(len(v)>=k for v,t in windows):
            result[name] = scale_ceiling([common_window(v[:k],t) for v,t in windows])
    return result


def diagnostic(row,audit,cone,check,bias):
    vec = signed(row,"refine")
    lim = row["refine"]["limit_pct"]
    require(vec==audit["original_signed_pct"] and row["tier"]==audit["tier"],
            "inconsistent reference order")
    require(isclose(sum(audit["components_mm"].values()),audit["error_mm"],abs_tol=1e-6),
            "invalid centre decomposition")
    ind = audit["independent"]
    projected = ind["height_projected_mm"]
    c = cos(radians(ind["plane_angle_deg"]))
    require(c>.01, "invalid vertical reference")
    model_h = projected/c
    err = audit["vertical_residual_mm"]
    z = audit["optical_z_mm"]
    cam = check["camera"]
    # Body tilt w.r.t. the camera is bounded using the independent normal
    # as a bridge. This is deliberately conservative when fits disagree.
    tilt = min(90.,abs(audit["original"]["pitch_deg"])+audit["prior_angle_deg"]+
               ind["plane_angle_deg"])
    radius = audit["range_mm"]+.5*cam["baseline_mm"]
    info = dict(tier_mm=row["tier"], signed_pct=vec, **axes(vec,lim),
                initial_worst_side_floor_pct=local_bound(signed(row,"auto")),
                raw_height_error_mm=err, equivalent_height_px=err*cam["fy"]/z,
                reprojection_only_deg=orientation(vec[2],lim), tilt_cap_deg=tilt,
                focal_ratio_ceiling=focal_limit(vec[2],lim,tilt),
                shortening_needed_pct=max(0.,100.*(vec[2]-lim)/(100.+vec[2])),
                shortening_cap_pct=disparity_bound(z,radius,model_h,tilt,
                    cam["fx"]*cam["baseline_mm"],bias),
                split_angle_deg=audit["split_angle_deg"], split_mm=audit["split_height_mm"],
                refit_angle_deg=audit["prior_angle_deg"], up_angle_deg=ind["plane_angle_deg"],
                fixed_vector_error_mm=err+projected-model_h,
                base_rays_error_mm=err+median(p[1] for p in ind["pixel_base"])-model_h,
                cone_radius_gap_mm=[cone[k]["min_r_offset_mm"] for k in ("original","re_fit")],
                cone_relaxed_deg=[cone[k]["relaxed_min_tilt_deg"] for k in ("original","re_fit")],
                radial_term_mm=audit["components_mm"]["ground_radius"],range_error_mm=audit["error_mm"])
    if "lid_mm" in ind:
        low,centre,high = ind["lid_mm"]
        info.update(lid_error_mm=err+centre-model_h,lid_iqr_mm=high-low)
    variants = [signed(row,method) for method in ("auto","six","refine","with_reference","reference_refine")]
    info["height_span_pct"] = [f(v[2] for v in variants if v is not None) for f in (min,max)]
    return info


def audit(primary,published,comparison,reference,cone):
    p,stamp = primary
    q,_ = published
    a,_ = comparison
    r,rstamp = reference
    c,_ = cone
    require(stamp==r["scores"] and p["source"]==r["prediction"] and c["score"]==rstamp,
            "inconsistent receipts")
    require(not a["changes"],"axis comparison has changed")
    data,older,control = map(score_rows,(p,q,a))
    require(data.keys()==older.keys()==control.keys(),"wrong E97 cohort")
    for token,row in data.items():
        others = (older[token],control[token])
        require(all((row["role"],row["tier"])==(t["role"],t["tier"]) for t in others),
                "wrong split")
        outcomes = [row["refine"],older[token]["refine"],control[token]["refine"],
                    control[token]["free_axis"]]
        require(all(all(v.get(k)==outcomes[0].get(k) for v in outcomes[1:])
                    for k in ("signed_pct","pass_sides","pass_all","false","reason")),
                "different incumbent")
    measured = [r0 for r0 in data.values() if r0["role"]=="measured"]
    earlier = [r0 for r0 in data.values() if r0["role"]=="earlier"]
    limits = {v["tier"]:v["refine"]["limit_pct"] for v in measured}
    require(all(v["refine"]["limit_pct"]==limits[v["tier"]] for v in measured) and
            limits=={500:1.,1000:1.5,2000:2.,3000:3.},
            "tolerance mismatch")
    check = r["alignment"]
    require(check["epoch"]==97 and check["n"]==20, "wrong checkerboard cohort")
    shift = max(abs(x["hardware"]["shift_hypothesis_px"]) for x in check["checks"].values())
    details = [diagnostic(x,y,z,check,shift) for x,y,z in
               zip(measured,r["results"],c["rows"],strict=True)]
    return dict(measured=totals(measured,limits), earlier=totals(earlier,limits),
                false_positives=sum(v["refine"]["false"] for v in data.values() if v["role"]=="empty"),
                max_rounding_mm=max(abs(v["rounding_mm"]) for v in r["results"]),
                max_camera_component_mm=max(abs(v["components_mm"]["camera_height"])
                                            for v in r["results"]),
                checker_bias_scenario_px=shift, cone_radius_px=c["radius"],
                calibration={k:check["camera"][k] for k in ("fx","fy","baseline_mm","d_cx")},
                board_summary={k:{name:b["hardware"][name] for name in ("pitch_x_mm","pitch_y_mm",
                               "dy_p95_px","shift_hypothesis_px")} for k,b in check["checks"].items()},
                measured_residuals=sorted(details,key=lambda x:(x["tier_mm"],x["signed_pct"][0])))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("primary","published","comparison","reference","cone"):
        cli.add_argument(arg,help="sealed development receipt basename")
    names = vars(cli.parse_args())
    packets = [receipt(k,names[key]) for key,k in zip(names,
               ("precision_scores","precision_scores","axis_scores","refcheck_score","refcheck_cone"),
               strict=True)]
    print(json.dumps(audit(*packets),ensure_ascii=False,indent=2,allow_nan=False))
