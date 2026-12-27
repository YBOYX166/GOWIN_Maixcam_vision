"""Compare local OHX1 run evidence to pinned semantic results and dependencies."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT/".sim_out/v20/compact"


def verify(ok, reason):
    if not ok:
        raise AssertionError(reason)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def check():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--sources-only", action="store_true")
    args.add_argument("--generated-only", action="store_true")
    opts = args.parse_args()
    pinned = read(HERE/"receipt.json")
    verify(pinned["physical"] is False and pinned["simulation_only"] is True,"scope")
    for path, sig in pinned["sources"].items():
        verify(digest(ROOT/path)==sig, f"source changed {path}")
    print("PASS",len(pinned["sources"]),"pinned source files")
    if opts.sources_only:
        return
    for name, key in (("actual.bin","app_sha256"),("gmii.bin","mux_sha256")):
        verify(digest(OUT/name)==pinned["rtl"][key],name)
    print("PASS RTL datagrams and mux output")
    cases = ["generated_loss","reject"]
    if not opts.generated_only:
        cases += ["identity","optics_loss"]
    for name in cases:
        run = read(OUT/(name+".json"))
        for field, val in pinned[name].items():
            if field not in ("peak_mb","timings_ms","final_join_ms"):
                verify(run[field]==val,(name,field))
        if name != "reject":
            verify(run["slots"]==8 and run["verified_bytes"]==51609600,name)
            for k,v in pinned["budget"].items():
                verify(run["budget"][k]==v,k)
            verify(run["budget"]["temporal"]["packets"]==sum(run["xorless_temporal_estimate"]),name)
            verify(len(run["timings_ms"])==8 and min(run["timings_ms"])>=0,name)
            print(f"PASS {name} 8 exact exposures, max restore {max(run['timings_ms']):.2f} ms, "
                  f"native recheck {run['final_join_ms']:.2f} ms")
        else:
            print("PASS",len(run["faults"]),"rejections")
        for path,sig in run["source"].items():
            verify(digest(ROOT/path)==sig,f"run input changed {path}")


if __name__=="__main__":
    check()
