"""Frozen fit -> held optical challenge -> read-only workstation association.

No runtime registration. Diagnostic and unevaluated receipts have no metric
ID. The static reviewed set remains empty until a separate physical review.
"""
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path
from types import MappingProxyType
from zlib import crc32

import cv2
import numpy as np

from .. import wire
from ..hd_probe import camera
from . import optics, storage, warp
from .observations import (Card, HELD, SLOTS, VERSION, decode, json_bytes, need, unique)

TRAIN = tuple(i for i in range(1, SLOTS+1) if i not in HELD)
# Future pins require reviewed hardware evidence (receipt SHA, firmware ID,
# installed CRC, eye mapping, bound profile epoch and peer). A caller-provided
# hash or the digest prefix of a synthetic calibration is not an approval.
_APPROVED = MappingProxyType({})
DIAGNOSTIC_IDS = frozenset((0, 0x06000001, 0x7f200020, 0x7f200021))


def _digest(body):
    return sha256(body).hexdigest()


def _source():
    folder = Path(__file__).resolve().parent
    paths = [folder / name for name in ("observations.py", "optics.py", "warp.py",
                                        "review.py", "storage.py")]
    paths += [Path(wire.__file__), storage.ROOT / "software/host_pc/calibration_pack_v9.py",
              storage.ROOT / "verification/sim_python/calib_and_lut.py"]
    return dict(opencv=cv2.__version__, numpy=np.__version__,
                hashes={p.name: _digest(p.read_bytes()) for p in paths})


def _manifest(folder):
    files = sorted(folder.glob("pose*.json"))
    need(files == [folder/f"pose{i:02d}.json" for i in range(1, SLOTS+1)], "incomplete_protocol")
    need(all(p.resolve() == p and p.is_file() and p.stat().st_size < 32000 for p in files),
         "unexpected_observation_path")
    return {p.name: _digest(p.read_bytes()) for p in files}


def _training(run, card, simulated):
    directory = storage.folder(run)
    hashes = _manifest(directory)
    rows = []
    # Reserved poses contribute only their opaque hash. No validation
    # coordinate can influence lens, output focal length or node positions.
    for i in TRAIN:
        p = directory / f"pose{i:02d}.json"
        payload = p.read_bytes()
        need(_digest(payload) == hashes[p.name], "changed_observation")
        row = decode(payload, card, run, i, simulated=simulated)
        unique(rows, row)
        rows.append(row)
    return rows, hashes


def _new(path, body):
    with path.open("xb") as stream:
        stream.write(body)
    return _digest(body)


def _read(path):
    need(path.resolve() == path and path.is_file() and path.stat().st_size < 262144,
         "invalid_receipt_path")
    return path.read_bytes()


def train(run, card, *, simulated):
    """Seal the train-only camera and table, before decoding the held rows."""
    need(type(simulated) is bool and type(card) is Card, "calibration_mode")
    folder = storage.folder(run)
    source = _source()
    rows, hashes = _training(run, card, simulated)
    cal = optics.train(card, rows)
    grid, _, report = warp.build(cal)
    chunks = warp.datagrams(grid, 1)
    f, _, cx, _ = cal["P1"][0]
    params = dict(FX_INT=int(f), FY_INT=int(f), CX_INT=int(cx), CY_INT=int(cal["P1"][1][2]),
                  FB_MM_Q6=round(64.*f*cal["baseline_mm"]), GRID_CRC=crc32(grid),
                  BUF_ROWS=warp.BUF_ROWS, LOOKAHEAD_Y=warp.LOOKAHEAD, LOOKBACK_Y=warp.LOOKBACK)
    record = dict(schema=VERSION, run=run, simulated=simulated, raw_epoch=rows[0].epoch,
                  sensor_mode=rows[0].sensor_mode,
                  swap=rows[0].swap, peer=rows[0].peer, card=asdict(card), inputs=hashes,
                  source=source, fit_poses=TRAIN, reserved_poses=HELD, optics=cal, warp=report,
                  hardware=params, preview_chunks=len(chunks), packet_example_epoch=1,
                  packet_example_sha256=_digest(b"".join(chunks)), registered=False, calib_id=0)
    need(_source() == source and _manifest(folder) == hashes, "changed_training_source")
    need(not (folder / "training.json").exists(), "training_already_sealed")
    _new(folder / "candidate_q4_le.bin", grid)
    return _new(folder / "training.json", json_bytes(record))


@dataclass(frozen=True)
class Receipt:
    body: bytes
    grid: bytes

    @property
    def digest(self):
        return _digest(self.body)


def evaluate(run, seal, *, simulated):
    """Open only the four held poses for the independent optical challenge."""
    folder = storage.folder(run)
    data = _read(folder / "training.json")
    need(_digest(data) == seal, "wrong_training_digest")
    record = json.loads(data)
    need(record["schema"] == VERSION and record["run"] == run and
         record["simulated"] is simulated and record["registered"] is False and
         record["calib_id"] == 0 and record["source"] == _source() and
         tuple(record["fit_poses"]) == TRAIN and tuple(record["reserved_poses"]) == HELD and
         record["inputs"] == _manifest(folder), "changed_evidence")
    card = Card(**record["card"])
    grid = _read(folder / "candidate_q4_le.bin")
    need(_digest(grid) == record["warp"]["grid_sha256"] and
         crc32(grid) == record["hardware"]["GRID_CRC"], "changed_grid")
    maps = warp.expand(grid)
    old = storage.load(run, card, simulated=simulated)
    need(len(old) == SLOTS, "missing_observation")
    reserved = tuple(old[k-1] for k in HELD)
    cam, check = optics.challenge(card, reserved, record["optics"], maps)
    need(_source() == record["source"] and _manifest(folder) == record["inputs"] and
         _read(folder / "candidate_q4_le.bin") == grid, "changed_validation_source")
    receipt = Receipt(json_bytes(dict(training_sha256=seal, candidate=record, validation=check,
                                      camera=cam, physical_review=False, verified_metric=False)), grid)
    _new(folder / "review.json", receipt.body)
    return receipt


def read(run):
    folder = storage.folder(run)
    return Receipt(_read(folder / "review.json"), _read(folder / "candidate_q4_le.bin"))


def bind(profile, receipt, *, installed_crc32):
    """Return the audited camera only for a pinned physical installation.

    The supplied CRC must come from installation evidence, never from the
    candidate file. A still-camera receipt cannot authorize OSH4 by itself.
    """
    need(type(profile) is wire.Profile and profile.calib_id not in DIAGNOSTIC_IDS and
         profile.calib_id >> 16 != 0x7f20, "diagnostic_or_uncalibrated_profile")
    need(type(receipt) is Receipt and type(receipt.body) is bytes and type(receipt.grid) is bytes
         and type(installed_crc32) is int and installed_crc32 == crc32(receipt.grid),
         "installation_crc")
    metadata = json.loads(receipt.body)
    entry = metadata["candidate"]
    need(entry["simulated"] is False and entry["schema"] == VERSION and
         _digest(receipt.grid) == entry["warp"]["grid_sha256"] and
         entry["hardware"]["GRID_CRC"] == installed_crc32, "untrusted_calibration")
    need(entry["swap"] is profile.swap and tuple(entry["peer"]) == profile.peer,
         "installed_eye_or_peer_mismatch")
    pin = _APPROVED.get(profile.calib_id)
    need(pin is not None and pin == (receipt.digest, profile.cfg_epoch, installed_crc32,
                                     profile.swap, profile.peer), "physical_review_required")
    return MappingProxyType(camera(metadata["camera"], require_hd=True))
