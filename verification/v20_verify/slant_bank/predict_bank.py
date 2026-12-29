"""One pass, no expected disparities used by any matcher."""
import sys
from time import perf_counter

from sparse import np,directory,budget,proof,LIVE,data,digest,export,require
from bank import candidates


def run(label):
    before=proof()
    dest=directory(label,create=True)
    receipts=[]
    timer=[]
    n=0
    for name,_,i,f,_,x,y,*unused in data():
        start=perf_counter()
        candidate=candidates(f["left"],f["right"],x,y)
        timer.append((perf_counter()-start)*1000.)
        table=np.stack((x,y,candidate.plain.code,candidate.slopes.code,candidate.paired,
                        candidate.slopes.slope),axis=1).astype("<i2")
        file=dest/f"{len(receipts):02}.npy"
        with file.open("xb") as out:
            np.save(out,table,allow_pickle=False)
        receipts.append([name,i,len(x),digest(file)])
        n+=len(x)
        del f,candidate,unused,table
        if not i:
            print("visits_started",(len(receipts)+2)//3,"of",21,flush=True)
    require(len(receipts)==63 and before==proof(),"source_changed")
    manifest=dict(source=before,input=LIVE,files=receipts,synthetic=True,offline_y8=True,
                  authority=False,sites=n,peak_mib=budget(),
                  time_ms=np.percentile(timer,[50,95,100]).round(2).tolist())
    print("SEALED",export(dest/"index.json",manifest),n,manifest["peak_mib"],manifest["time_ms"])


if __name__=="__main__":
    run(sys.argv[1])
