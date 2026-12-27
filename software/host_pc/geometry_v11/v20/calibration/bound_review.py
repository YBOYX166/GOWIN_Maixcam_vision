"""Train and challenge explicitly bound RAW poses; v1 synthetic receipts stay intact.

Optical fitting, holdouts, hardware quantization and camera approval are the
existing implementations. Only the input envelope and its source manifests
are extended here.
"""
from dataclasses import asdict
import json
from pathlib import Path
from zlib import crc32

from . import binding, optics, review as v1, storage, warp
from .observations import Card, HELD, SLOTS, VERSION, json_bytes, need


def source():
    manifest = v1._source()
    extra = [Path(__file__).with_name(k) for k in
             ("binding.py","bound_review.py","field.py","__main__.py","installation.py")]
    extra.append(storage.ROOT / "verification/v20_verify/combo/command.py")
    manifest["hashes"].update({p.name:v1._digest(p.read_bytes()) for p in extra})
    return manifest


def train(run, card, *, simulated):
    need(type(simulated) is bool and type(card) is Card, "calibration_mode")
    root = storage.folder(run)
    fixed, inputs = source(), v1._manifest(root)
    rows,proof = binding.records(run,card,simulated=simulated,manifest=inputs)
    need(len(rows)==len(v1.TRAIN) and proof is not None,"missing_training_poses")
    cal = optics.train(card,rows)
    grid,_,info = warp.build(cal)
    chunks = warp.datagrams(grid,1)
    f,_,cx,_ = cal["P1"][0]
    hw = dict(FX_INT=int(f), FY_INT=int(f), CX_INT=int(cx), CY_INT=int(cal["P1"][1][2]),
              FB_MM_Q6=round(64.*f*cal["baseline_mm"]), GRID_CRC=crc32(grid),
              BUF_ROWS=warp.BUF_ROWS, LOOKAHEAD_Y=warp.LOOKAHEAD, LOOKBACK_Y=warp.LOOKBACK)
    entry = dict(schema=VERSION, run=run, simulated=simulated, raw_epoch=rows[0].epoch,
                 sensor_mode=proof.pin.mode, input_format=proof.pin.format,
                 input_schema=binding.VERSION,raw_recipe_sha256=proof.pin.recipe_sha256,
                 raw_status=proof.before.hex(),swap=rows[0].swap,peer=rows[0].peer,
                 card=asdict(card),inputs=inputs,source=fixed,fit_poses=v1.TRAIN,reserved_poses=HELD,
                 optics=cal,warp=info,hardware=hw,preview_chunks=len(chunks),packet_example_epoch=1,
                 packet_example_sha256=v1._digest(b"".join(chunks)),registered=False,calib_id=0)
    binding.check_candidate(entry)
    need(source()==fixed and v1._manifest(root)==inputs,"changed_training_source")
    need(not (root/"training.json").exists(),"training_already_sealed")
    v1._new(root/"candidate_q4_le.bin",grid)
    return v1._new(root/"training.json",json_bytes(entry))


def evaluate(run, seal, *, simulated):
    root = storage.folder(run)
    data = v1._read(root/"training.json")
    need(v1._digest(data)==seal,"wrong_training_digest")
    entry = json.loads(data)
    need(type(simulated) is bool and entry["simulated"] is simulated and
         entry["run"]==run and entry["schema"]==VERSION and entry["registered"] is False and
         entry["calib_id"]==0 and entry["source"]==source() and
         tuple(entry["fit_poses"])==v1.TRAIN and tuple(entry["reserved_poses"])==HELD and
         entry["inputs"]==v1._manifest(root),"changed_evidence")
    pin = binding.check_candidate(entry)
    grid = v1._read(root/"candidate_q4_le.bin")
    need(v1._digest(grid)==entry["warp"]["grid_sha256"] and
         crc32(grid)==entry["hardware"]["GRID_CRC"]==entry["warp"]["grid_crc32"],"changed_grid")
    card = Card(**entry["card"])
    rows,proof = binding.records(run,card,simulated=simulated)
    need(len(rows)==SLOTS and proof.pin==pin and proof.before.hex()==entry["raw_status"],
         "changed_mode_or_incomplete_set")
    held = tuple(rows[k-1] for k in HELD)
    cam,check = optics.challenge(card,held,entry["optics"],warp.expand(grid))
    need(entry["source"]==source() and entry["inputs"]==v1._manifest(root) and
         data==v1._read(root/"training.json") and grid==v1._read(root/"candidate_q4_le.bin"),
         "changed_validation_source")
    receipt = v1.Receipt(json_bytes(dict(training_sha256=seal,candidate=entry,validation=check,
                         camera=cam,physical_review=False,verified_metric=False)),grid)
    v1._new(root/"review.json",receipt.body)
    return receipt
