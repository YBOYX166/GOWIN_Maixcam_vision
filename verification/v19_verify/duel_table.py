"""Join already sealed development score sheets, without reopening any image."""
from argparse import ArgumentParser
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
from pathlib import Path
import dev_roll as d
from dev_roll import require
import grade


def digest(name):
    return sha256(d.path(name).read_bytes()).hexdigest()


def read_pair(file):
    score = d.read(file)
    pack = d.read(score["name"])
    require(score["type"]=="duel_grade_v1" and pack["type"]=="duel_e97_v1" and
            score["route"]==pack["route"] and score["prediction"]==digest(score["name"]) and
            all(x["development_only"] is True and
                x["accuracy_verified"] is x["board"] is x["blind"] is False for x in (score,pack)),
            "scope / prediction mismatch")
    require(pack["methods"]==["refine","solo","cascade"] and
            len(pack["rows"])==len(score["rows"])==27 and
            set(pack["rows"])=={r["source"] for r in score["rows"]}, "wrong roll")
    require(score["grader"]==sha256(Path(grade.__file__).read_bytes()).hexdigest() and
            score["scorer"]==sha256(Path(__file__).with_name("duel_score.py").read_bytes()).hexdigest(),
            "scoring code changed")
    with redirect_stdout(StringIO()):
        require(score["summary"]==grade.report(score["rows"],pack["methods"]), "summary changed")
    for r in score["rows"]:
        item = pack["rows"][r["source"]]
        pick = "solo" if "dims" in item["solo"] else "refine"
        require(item["cascade"]==item[pick] and r["cascade"]==r[pick], "unreported fallback")
        for k in pack["methods"]:
            actual, recorded = item[k],r[k]
            if r["role"]=="empty":
                require(recorded["false"]==("dims" in actual),"wrong false count")
            elif "reason" in actual:
                require(recorded["reason"]==actual["reason"] and not recorded["pass_sides"],
                        "wrong refusal")
            else:
                estimate = [*actual["dims"],actual["volume_cm3"]]
                if r["role"]=="measured":
                    estimate.append(actual["rig_range_mm"])
                require(d.np.allclose(estimate,recorded["estimate"],rtol=1e-9),"wrong prediction")
                e = abs(d.np.array(estimate)/recorded["truth"]-1.)*100.
                limit = {500:1.,1000:1.5,2000:2.,3000:3.}[r["tier"]]
                require(d.np.allclose(e,recorded["rel_pct"]) and
                        recorded["pass_sides"]==(max(e[:3])<limit) and
                        (r["role"]!="measured" or recorded["pass_all"]==(max(e)<limit)),
                        "invalid joint gate")
    return pack,score


def summarize(files):
    stats, receipts, decisions = {}, {}, {}
    control = None
    print("route arm  outputs  measured-LWH  LWHVR  earlier-LWH  empty-FP  extra-ms-50/95")
    for file in files:
        pack,s = read_pair(file)
        route = pack["route"]
        require(route not in stats, "duplicate route")
        base = (pack["grid_digest"],pack["camera"],{r["source"]:
                (r["role"],r["tier"],r["refine"],pack["rows"][r["source"]]["refine"])
                for r in s["rows"]})
        if control is None:
            control = base
        require(base==control, "changed control, roles, labels or camera")
        arm = "solo" if route in ("button","action") else "cascade"
        info = s["summary"][arm]
        decisions[route] = {r["source"]:r[arm] for r in s["rows"] if r["role"]!="empty"}
        n = info["earlier"]["outputs"]+info["measured"]["outputs"]
        times = d.summary([t["trial"]["extra_ms"] for t in pack["rows"].values()])
        solo = sum("dims" in r["solo"] for r in pack["rows"].values())
        print(route,arm,n,info["measured"]["sides"],info["measured"]["all5"],
              info["earlier"]["sides"],info["false"],times[0],times[2])
        stats[route] = dict(arm=arm, output=n, solo=solo, trial_ms=times, rates=info, vs_auto=s["delta"])
        receipts[route] = dict(score=file,score_sha=digest(file),pred_sha=s["prediction"])
        if route=="action":
            stats[route]["same_auto"] = sum(r["solo"]==r["refine"] for r in pack["rows"].values())
    require({"button","action"}<=set(stats), "both button arms required")
    before, after = decisions["button"],decisions["action"]
    extra = dict(gained=sum(not before[k]["pass_sides"] and x["pass_sides"] for k,x in after.items()),
                 lost=sum(before[k]["pass_sides"] and not x["pass_sides"] for k,x in after.items()),
                 new_elsewhere=sum(not x["pass_sides"] and any(v[k]["pass_sides"]
                                  for v in decisions.values()) for k,x in after.items()))
    print("static paired",extra,"identical automatic outcomes",stats["action"]["same_auto"])
    d.save("duel_summary",dict(type="historical_e97_comparison",stats=stats,
           static_delta=extra,receipts=receipts,board=False,blind=False,development_only=True,
           source=sha256(Path(__file__).read_bytes()).hexdigest()))


if __name__=="__main__":
    parser = ArgumentParser()
    parser.add_argument("files",nargs="+")
    summarize(**vars(parser.parse_args()))
