"""Geometry only, using already frozen ungraded development coordinates."""
import argparse
from collections import Counter
from pathlib import Path
import sys
from time import perf_counter
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"vantage"))
from survey import records


def audit(roll):
    rows = list(records(roll))
    from geometry_v11 import measure
    from geometry_v11.panels import need
    from geometry_v11.v20 import roof_room
    need(len(rows)==(27 if roll=="e97" else 21),"incomplete_archive")
    notices,changes,ms = Counter(),Counter(),[]
    for p,c in rows:
        if not p or "dims" not in p:
            notices["unavailable"] += 1
            continue
        need(p["accuracy_verified"] is False,"not_development")
        valid = measure.geometry(p["dims"],p["corners"],c,p["xyz"])
        for k in ("corners","xyz","rig_range_mm","volume_cm3","dims"):
            need(np.allclose(valid[k],p[k]),"geometry_changed")
        start = perf_counter()
        r = roof_room.survey([p["corners"]],c)
        ms.append((perf_counter()-start)*1000)
        need(r["diagnostic_only"] and r["simulated"]
             and not r["metric_authorized"] and not r["accuracy_verified"],"authority")
        item = r["views"][0]
        notices[item["reason"]] += 1
        changes[r["status"]] += 1
        if r["suggested"]:
            need(r["suggested"]["views"][0]["reason"]=="covered","unsafe_cue")
    print("ordered_count",len(rows),"observations",len(ms))
    print("current",dict(notices),"forecast",dict(changes))
    print("preflight_ms_p50_p95",np.round(np.percentile(ms,[50,95]),3).tolist())


if __name__=="__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("roll",choices=("e97","hd"))
    audit(arg.parse_args().roll)
