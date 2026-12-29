"""Byte equality against seven development cases and an analytical positive.

Use the original input reader, holdout checks and the stored eight-plan seal.
One group at a time. No physical data or publication authority.
"""
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"differential"))
from paired import groups,ref,hd,differential,review_once,require,peak
from paired_stencil import PLAN
from geometry_v11.v20 import print_fast  # Exclude import time from both paths.

ORDERED = "ad01d5f9316d98f803f6107987eec9c159b2010c908b5407b0b816f02f896f8f"


def compare():
    ref.isolated()
    order = sha256()
    saved = [[],[]]
    accepted = 0
    for i,(views,live,_,old) in enumerate(groups()):
        times,plans = [0.,0.],[None,None]
        checks = 0
        def watch():
            nonlocal checks
            checks += 1
        for j in (i%2,1-i%2):
            require(ref.psutil.virtual_memory().available>2450*2**20 and peak()<300,"postpone_low_ram")
            start = perf_counter()
            plans[j] = differential.freeze(views,confirmed=True,same_support=True,batched=True,
                        quick_print=bool(j),checkpoint=watch if j else None)
            times[j] = (perf_counter()-start)*1.e3
            saved[j].append(times[j])
        require(checks>0 and plans[0].payload==plans[1].payload
                and plans[0].digest==plans[1].digest, "changed_"+str(i))
        order.update(bytes.fromhex(plans[1].digest))
        oracle = ref.work.review(plans[0],live,independent=True)
        current = review_once.review(plans[1],live,independent=True)
        require(hd._plain(oracle)==hd._plain(current),"review_mismatch")
        if old is None:
            require(i==7 and plans[1].digest==PLAN and current["accepted"],"missing_positive")
        else:
            require(old["accepted"]==current["accepted"] and
                    old["detail"]["vetoes"]==current["detail"]["vetoes"],"changed_veto")
        accepted += int(current["accepted"])
        print(i+1,*(round(t,2) for t in times),current["reason"],checks,peak(),flush=True)
        del views,live,plans
    ref.isolated()
    require(len(saved[0])==8 and accepted==1 and order.hexdigest()==ORDERED, "different_source")
    print("plans",order.hexdigest())
    print("seven median/total ms",[(round(median(r[:7]),2),round(sum(r[:7]),2)) for r in saved])
    print("faster",sum(a>b for a,b in zip(*saved,strict=True)), "of 8")


if __name__=="__main__":
    compare()
