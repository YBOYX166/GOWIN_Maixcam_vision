"""Explicit MODE and build binding around *one* RAW_ONLY burst.

RGB565 MODE 2 and Y8 MODE 3 differ by just 0.23% in nominal frame time.
The legacy PoseCorners.sensor_mode is a clock-family check only. Never use
it to decide the sensor format. A separate hardware OHG4 observation is
required both before and after every new burst.
"""
from dataclasses import dataclass
from hashlib import sha256
import json
import re
from time import perf_counter

import numpy as np

from .. import wire
from . import observations as obs, storage
from .observations import need, json_bytes

VERSION = "PG200-OSH4-RAW-OHG4-v2"
PERIODS = (*obs.PERIODS,1892*750*27.e6/59.2e6)


@dataclass(frozen=True)
class Pin:
    mode: int
    recipe_sha256: str

    def __post_init__(self):
        need(type(self.mode) is int and self.mode in range(4) and
             type(self.recipe_sha256) is str and
             re.fullmatch("[0-9a-f]{64}", self.recipe_sha256) and
             int(self.recipe_sha256[:8],16)>0, "reviewed_raw_firmware_required")

    @property
    def format(self):
        return "Y8" if self.mode==3 else "RGB565"

    def check(self, data, swap, peer):
        from .field import codec
        need(type(data) is bytes and len(data)==44,"raw_status_length")
        got = codec().grid_reply(data)
        expected = dict(profile="raw", installed=False, fault=False, sensor_mode=self.mode,
                        swap=swap, cfg_epoch=1, calib_id=0, measured_crc32=0, node_bytes=0,
                        acked_chunks=0, source_ip=peer[0], port=peer[1],
                        build_id=int(self.recipe_sha256[:8],16))
        for k,v in expected.items():
            need(type(got.get(k)) is type(v) and got[k]==v,"wrong_raw_"+k)

    def timing(self, row):
        row.validate()
        periods = np.array([wire.forward(a,b,wire.MASK64)
                            for a,b in zip(row.ticks,row.ticks[1:])])
        expected = PERIODS[self.mode]
        lines = np.array(row.line_l)+np.array(row.line_r)
        err = abs(np.median(periods)/np.asarray(PERIODS)-1.)
        need(err[self.mode] < np.min(np.delete(err,self.mode)) and
             np.max(abs(periods/expected-1.))<=.006 and
             np.max(abs(lines*375./expected-1.))<=.006,"declared_mode_timing")


@dataclass(frozen=True)
class Proof:
    pin: Pin
    before: bytes
    after: bytes

    def check(self, row):
        need(type(self.pin) is Pin, "invalid_raw_pin")
        self.pin.check(self.before,row.swap,row.peer)
        self.pin.check(self.after,row.swap,row.peer)
        need(self.before==self.after,"changed_raw_firmware")
        self.pin.timing(row)


def _read_status(port):
    from .field import codec
    command = codec()
    port.write(command.grid_request())
    deadline = perf_counter()+.5
    buf = bytearray()
    while len(buf)<command.REPLY_SIZE and perf_counter()<deadline:
        buf.extend(port.read(command.REPLY_SIZE-len(buf)))
    need(len(buf)==command.REPLY_SIZE,"no_raw_firmware_status")
    return bytes(buf)


def transaction(port, binding, receive, pin):
    """One acquisition, no automatic retries. Wrong MODE aborts before a RAW request."""
    from .field import request_burst
    need(type(binding) is wire.RawProfile and type(pin) is Pin,"raw_binding_required")
    before = _read_status(port)
    pin.check(before,binding.swap,binding.peer)
    frames = request_burst(port,binding,receive)
    after = _read_status(port)
    pin.check(after,binding.swap,binding.peer)
    need(before==after,"changed_raw_firmware")
    return frames, Proof(pin,before,after)


def encode(row, proof, card, run, slot, *, simulated):
    proof.check(row)
    need(simulated or not (row.session>>16==0x7f20 or row.session==0x06000001),
         "diagnostic_session")
    observation = json.loads(obs.encode(row,card,run,slot,simulated=simulated))
    part = dict(schema=VERSION, sensor_mode=proof.pin.mode,input_format=proof.pin.format,
                raw_recipe_sha256=proof.pin.recipe_sha256,before=proof.before.hex(),
                after=proof.after.hex(),observation=observation)
    return json_bytes(dict(record=part,sha256=sha256(json_bytes(part)).hexdigest()))


def decode(body, card, run, slot, *, simulated):
    data = json.loads(body)
    need("record" in data and data["record"].get("schema")==VERSION,"unbound_legacy_pose")
    r = data["record"]
    pin = Pin(r["sensor_mode"],r["raw_recipe_sha256"])
    proof = Proof(pin,bytes.fromhex(r["before"]),bytes.fromhex(r["after"]))
    row = obs.decode(json_bytes(r["observation"]),card,run,slot,simulated=simulated)
    need(encode(row,proof,card,run,slot,simulated=simulated)==body,"invalid_binding_seal")
    return row,proof


def records(run,card,*,simulated,manifest=None):
    """The training path uses an immutable manifest and skips all held coordinates."""
    folder = storage.folder(run)
    files = sorted(folder.glob("pose*.json"))
    need(len(files)<=obs.SLOTS,"too_many_poses")
    rows, first = [], None
    for i,path in enumerate(files,1):
        need(path==folder/f"pose{i:02d}.json" and path.resolve()==path and
             path.is_file() and path.stat().st_size<32000,"missing_or_redirected_pose")
        if manifest is not None and i in obs.HELD:
            continue
        body = path.read_bytes()
        need(manifest is None or sha256(body).hexdigest()==manifest[path.name],"changed_pose")
        row,proof = decode(body,card,run,i,simulated=simulated)
        first = first or proof
        need(proof==first,"mixed_raw_build_or_mode")
        obs.unique(rows,row)
        rows.append(row)
    return tuple(rows),first


def append(run,card,row,proof,*,simulated):
    old, prior = records(run,card,simulated=simulated)
    need(len(old)<obs.SLOTS and (prior is None or prior==proof),"mixed_raw_build_or_mode")
    obs.unique(old,row)
    slot = len(old)+1
    data = encode(row,proof,card,run,slot,simulated=simulated)
    root = storage.folder(run)
    root.mkdir(parents=True,exist_ok=True)
    with (root/f"pose{slot:02d}.json").open("xb") as f:
        f.write(data)
    return slot


def check_candidate(entry):
    """Link the new receipt's claimed format to its recorded on-board raw status."""
    need(entry.get("input_schema")==VERSION and type(entry.get("raw_status")) is str,
         "missing_raw_mode_proof")
    pin = Pin(entry["sensor_mode"],entry.get("raw_recipe_sha256"))
    need(pin.format==entry.get("input_format"),"raw_format_mismatch")
    pin.check(bytes.fromhex(entry["raw_status"]),entry["swap"],entry["peer"])
    return pin
