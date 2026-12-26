"""Byte-exact OSR3 Bank42 x DIM42 composition, without filesystem operations.

All three input maps use the common Guard42 source directory in depth_profile.vh.
Only the stager relocates those two initialization paths. Neither transform
changes the legacy files in place or exports the actual network parameters.
"""
from __future__ import annotations

if __package__:
    from . import bank42_source as bank, dim42_source as dim
else:
    import bank42_source as bank
    import dim42_source as dim


VERSION = "mix42-v1"
PROFILE = "depth_profile.vh"
ENGINE, INIT = dim.CHANGED
METER = b"module exposure_meter_v10 #("
QUEUE = "osr3_queue_v19.v"
CORE = "contest_mac_v9.v"
BRIDGE = "ms7210_v8.v"
ADDED = (QUEUE, "osr3_mac_v19.v", "osr3_xyz12_v19.v", "osr3_pack_v19.v")
REMOVED = (CORE, "contest_queue_v10.v", "osr2_mac_v19.v", "osr2_xyz10_v19.v", "osc9_header_v12.v")
CHANGED = (ENGINE, INIT)
TX_SOURCE = "f51163548be32afa3e29bd46ad0042832f1c1597bcb11d8c49ca473053f25c3e"
CAMERA_SOURCE = "242e0fc063f8b929315366457cdc7afb61494673712675e5859744b9cf0cede0"
TRIAL_SOURCE = "ca11d8c32976afd11e8f5bd11c4552c2e2fe18f74aa1de9960cc5cfd2f6dcca5"
digest = dim.digest
hashes = dim.hashes


def _need(ok, reason):
    if not ok:
        raise ValueError(reason)


def _meter(data: bytes):
    _need(data.count(METER) == 1, "expected a unique exposure meter")
    prefix, suffix = data.split(METER)
    _need(suffix.count(b"endmodule") == 1 and suffix.rstrip().endswith(b"endmodule"),
          "meter must be a self-contained suffix")
    return prefix, METER + suffix


def _camera_last(base, tx, camera):
    """Apply only the scoped camera delta to the already banked transport."""
    original, meter = _meter(base[ENGINE])
    header, old = _meter(tx[ENGINE])
    prior, new = _meter(camera[ENGINE])
    _need(prior == original and old == meter and new != meter and header != original,
          "camera and packet edits have overlapping owners")
    _need(tx[INIT] == base[INIT] != camera[INIT], "wrong controller owner")
    out = dict(tx)
    out[ENGINE] = header + new
    out[INIT] = camera[INIT]
    return out


def _transport_last(base, tx, transport):
    """Independently derive DIM42 first and apply the OSR3 substitutions last."""
    _need(tuple(transport.ADDED) == ADDED and tuple(transport.REMOVED) == REMOVED and
          (transport.ENGINE, transport.CORE, transport.BRIDGE) == (ENGINE, CORE, BRIDGE),
          "OSR3 recipe drift")
    fresh = dim.transform(base)
    fresh[ENGINE] = transport.engine(fresh[ENGINE], fresh[CORE])
    fresh[BRIDGE] = transport.bridge(fresh[BRIDGE])
    for key in REMOVED:
        del fresh[key]
    for key in ADDED:
        _need(key not in fresh, "duplicate OSR3 module")
        fresh[key] = tx[key]
    return fresh


def transform(base: dict[str, bytes], tx: dict[str, bytes], camera: dict[str, bytes],
              transport) -> dict[str, bytes]:
    """Require identical complete maps in both orders. transport is the sealed
    board19_osr3_stage module, using only its pure engine and bridge transforms.
    """
    _need(digest(base) == dim.PARENT_DIGEST, "wrong common Guard42 parent")
    _need(digest(tx) == TX_SOURCE, "wrong OSR3 Bank42 parent")
    _need(digest(camera) == CAMERA_SOURCE, "wrong DIM42 parent")
    _need(hashes(tx)[QUEUE] == bank.CANDIDATE, "wrong Bank42 queue")
    _need(set(tx)-set(base) == set(ADDED) and set(base)-set(tx) == set(REMOVED) and
          {k for k in base.keys() & tx.keys() if base[k] != tx[k]} == {ENGINE, BRIDGE},
          "unexpected transport delta")
    _need(set(camera) == set(base) and {k for k in base if camera[k] != base[k]} == set(CHANGED),
          "unexpected camera delta")
    out = _camera_last(base, tx, camera)
    independent = _transport_last(base, tx, transport)
    _need(out == independent, "camera and transport paths disagree")
    _need(out.keys() == tx.keys() and {k for k in tx if out[k] != tx[k]} == set(CHANGED)
          and len(out) == 66 and sum(k.endswith(".v") for k in out) == 61
          and digest(out) == TRIAL_SOURCE, "unexpected normalized MIX42 revision")
    return out
