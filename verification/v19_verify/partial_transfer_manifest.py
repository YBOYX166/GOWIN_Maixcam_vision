"""Shared provenance checks only. No estimator or label-reader imports."""
from hashlib import sha256
from pathlib import Path
import dev_roll as d
import duel_run
import precision_benchmark as control
from geometry_v11 import grid_cache
from geometry_v11.v19 import discover_planes

FROZEN = "duel_action_pred_20261227_131551_242631.json"
DIGEST = "8a96891c275d9aa1122640d0aca78935995a2137bf6cc3cca59d688746e8ebbf"
METHODS = ("single","pose_only","assisted")
KIND = "partial_transfer_e97_v1"


def baseline():
    pack = d.read(FROZEN)
    d.require(sha256(d.path(FROZEN).read_bytes()).hexdigest()==DIGEST and
              pack["type"]=="duel_e97_v1" and pack["route"]=="action" and
              pack["development_only"] is True and
              pack["board"] is pack["blind"] is pack["accuracy_verified"] is False,
              "not the fixed development baseline")
    rows = pack["rows"]
    d.require(len(rows)==27 and sum("dims" in row["refine"] for row in rows.values())==19,
              "unexpected enrollment")
    for row in rows.values():
        model = row["refine"]
        d.require(model==row["solo"]==row["cascade"]==duel_run.shape(model,pack["camera"]),
                  "reference disagreement")
    return pack


def source():
    items = [Path(__file__).resolve().with_name("partial_transfer"+s+".py")
             for s in ("","_manifest","_run","_score")]
    items += [Path(duel_run.__file__).resolve(),grid_cache.MODULE,grid_cache.STAMP,
              Path(duel_run.archive.decode.__code__.co_filename).resolve()]
    current = control.source()
    d.require(Path(discover_planes.__file__).resolve().relative_to(d.ROOT).as_posix()
              in current, "unfrozen plane solver")
    for p in items:
        current[p.relative_to(d.ROOT).as_posix()] = sha256(p.read_bytes()).hexdigest()
    return current


def validate(base,rows):
    d.require(set(base["rows"])==set(rows),"missing inputs")
    for uid,row in rows.items():
        model = base["rows"][uid]["refine"]
        transfer = row["pose_only"]
        d.require(model==row["single"] and transfer==duel_run.shape(transfer,base["camera"])
                  and row["assisted"]==(model if "dims" in model else transfer)
                  and row["attempted"]==("dims" not in model), "changed baseline")
        if "dims" in model:
            d.require(transfer==dict(reason="gallery_only"),"enrollment used as test")
        elif "dims" in transfer:
            ref = row["anchor"]
            d.require(ref!=uid and "dims" in base["rows"][ref]["refine"] and
                      d.np.allclose(transfer["dims"],base["rows"][ref]["refine"]["dims"],
                                    rtol=1.e-10,atol=1.e-8),"nonrigid or self transfer")
