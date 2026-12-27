"""Alternating-order, byte-for-byte test on the frozen diagnostic population."""
from hashlib import sha256
from paired import groups,ref,differential,review_once,hd,require,peak,perf_counter,median

PLAN = "764498ed9076f4be746a078f3ed8175f6637cf56969096393d51cee363ad412c"


def compare():
    ref.isolated()
    clock = [[],[]]
    summary = sha256()
    passed = 0
    for i,(views,live,_,previous) in enumerate(groups()):
        runs = [None,None]
        for j in (i%2,1-i%2):
            require(peak()<300 and ref.psutil.virtual_memory().available>2450*2**20,"memory")
            start = perf_counter()
            runs[j] = differential.freeze(views,confirmed=True,same_support=True,batched=bool(j))
            clock[j].append((perf_counter()-start)*1000.)
        require(runs[0].payload == runs[1].payload and runs[0].digest==runs[1].digest,
                "changed_payload_"+str(i))
        original = ref.work.review(runs[0],live,independent=True)
        current = review_once.review(runs[1],live,independent=True)
        require(hd._plain(original)==hd._plain(current),"review_mismatch")
        if previous is None:
            require(i==7 and runs[0].digest==PLAN and current["accepted"],"accepted_fixture")
        else:
            require(previous["accepted"]==current["accepted"] and
                    previous["detail"]["vetoes"]==current["detail"]["vetoes"],"old_veto")
        passed += int(current["accepted"])
        summary.update(bytes.fromhex(runs[1].digest))
        print(i+1,round(clock[0][-1],1),round(clock[1][-1],1),current["reason"],peak(),flush=True)
    ref.isolated()
    require(len(clock[0])==8 and passed==1,"control_failure")
    print("digest",summary.hexdigest())
    print("first seven median/total",[(round(median(r[:7]),2),round(sum(r[:7]),2)) for r in clock])
    print("faster",sum(a>b for a,b in zip(*clock,strict=True)),"of",len(clock[0]))


if __name__=="__main__":
    compare()
