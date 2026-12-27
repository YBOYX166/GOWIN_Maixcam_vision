"""Isolate algorithm results from latency and guard against empty controls.

One named input per process; any incomplete, reordered or unwitnessed run
is an error. Fast callbacks never certify hardware or physical accuracy.
"""
from argparse import ArgumentParser
import json
from walk import run, require

SHORT = "764498ed9076f4be746a078f3ed8175f6637cf56969096393d51cee363ad412c"
PLANS = {
    "turn": SHORT, "held": SHORT,
    "swap": "e3a6873e0f4d6088a98a6612a0b83339315fa92c6b5e340518cddc437f95b303",
    "lost": "61c8f1b42d0f25d0aa3a5488baff9296e32ed0854c957cedda801d44a23afa1b",
}
BASES = {
    "turn": ("25e2e5984cbd6129121b7eb5b7d03a8299420b92bdd26b0adfba3d2cb208a6c4",
             "3126178241b6a943b603d5f38bb287fb7c986bc1d18020cf57a4a855e4e852f0"),
    "swap": ("3e2cdfaf1f0a16125e2cd850d9980002b2b06a4bda2757e03a27fce578f06477",
             "f232abf3b30efaddca8cf7a70998777846ac6f18515bc38164208561fe01aa99"),
    "lost": ("3092b85323a07eac974ee96f771e17af2d9427d360223fa8151426b8c42147ab",
             "f203ca31e9bda6c2508dc73f319a47d73b0274063c4630a2c84b2766c43045b2"),
    "held": ("967b8f4931bd2c47448592ff81d1f88fff2b839f6d28bdd480da01abc7a9f28a",
             "3126178241b6a943b603d5f38bb287fb7c986bc1d18020cf57a4a855e4e852f0"),
}


def check(name, r, *, isolated_identity=False):
    mode = "turn" if name=="held" else name
    hold = name!="turn"
    require(r["mode"]==mode and r["seed"]==811 and r["hold"] is hold and
            r["analytic_only"] and all(r[k] for k in ("overlap","offload","staged",
                                                       "packed","paced","rebin")) and
            not any(r[k] for k in ("authorized","firmware","device","display")),"wrong_route")
    require((r["live_digest"],r["history_digest"])==BASES[name],"changed_input")
    require(r["plan"]==PLANS[name],"changed_plan")
    require(r.get("isolated_identity",False) is isolated_identity, "identity_route")
    if isolated_identity:
        usage = r.get("identity_usage") or {}
        require(usage.get("launched") is True and 0 < usage["peak_bytes"] < 60*2**20
                and abs(r["peak_sum_mib"]-r["peak_mib"]-usage["peak_bytes"]/2**20)<.11
                and r["peak_sum_mib"]<320, "missing_identity_receipt")
    n = 576 if hold else 474
    require(r["tracked"]==r["deliveries"]==n==sum(r["status_counts"].values())
            and not r["motion_error"] and r["queue"] <=12, "incomplete_tracker")
    cmds = [(1,27),(2,149 if mode=="swap" else 147),(3,271)]
    require(list(map(tuple,r["commands"]))==cmds and r["joins"]==[8]*3
            and r["stationary"]==[True]*3 and r["visit_reason"]==["ok"]*3,
            "incomplete_stops")
    require(r["retired"]==[114,221 if mode=="lost" else 235,n-13],"retirement")
    require(len(r["observed_by"])==len(r["ready_by"])==3 and not r["solved_late"]
            and all(1<=ready<=seen<=n-14 for ready, seen in
                    zip(r["ready_by"],r["observed_by"],strict=True)),"no_live_opportunity")
    if mode=="swap":
        require(r["continuity"]=="lost_bidirectional_flow" and r["decision"]=="unlinked_prints"
                and r["eligibility"]==[True,True,False],"wrong_swap_control")
    else:
        require(r["decision"]=="ok" and not r["vetoes"] and r["eligibility"]==[True]*3,
                "invalid_geometry_control")
    if mode=="turn":
        require(r["continuity"]=="consistent_visible_motion_only",
                "changed_positive")
        require(r["joint"]>0 and r["observed_by"][-1]<=r["first_joint"]<=r["last_joint"]<=n-14
                and 0<r["longest_joint"]<=r["joint"]<=r["last_joint"]-r["first_joint"]+1,
                "no_current_joint")
    else:
        require(r["joint"]==r["longest_joint"]==0 and r["first_joint"] is None
                and r["last_joint"] is None, "false_positive")
        if mode=="lost":
            require(r["continuity"]=="no_foreground" and
                    r["status_counts"].get("motion_witness_missing",0)>0, "untested_loss")
    # A missed timing target is a result, never a reason to select a new run.
    require(len(r["minimum_counts"])==3, "missing_window")
    return dict(structure=True, callback_rate=bool(
        r["mean"]>=40. and all(a is not None and a>=b
                              for a,b in zip(r["minimum_counts"],[40,200,400],strict=True))),
        ten_consecutive=(r["longest_joint"]>=10 if mode=="turn" else None))


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("name",choices=list(BASES))
    parser.add_argument("--isolated-identity",action="store_true")
    args = parser.parse_args()
    a = args.name
    r = run("turn" if a=="held" else a,overlap=True,hold=a!="turn",
            offload=True,staged=True,packed=True,paced=True,rebin=True,
            isolated_identity=args.isolated_identity)
    print(json.dumps(r,allow_nan=False,separators=(",",":")),flush=True)
    print("CHECK",json.dumps(check(a,r,isolated_identity=args.isolated_identity),sort_keys=True))
