"""Read-only check of the V20 ROM + loader status, never a profile writer.

The operator supplies an independently reviewed build ID, epoch and receipt
SHA. The wire reply reports one installation. A candidate match grants no
measurement access. Only review.bind() owns that decision.
"""
from hashlib import sha256
import json
from types import MappingProxyType
from zlib import crc32

from .. import wire
from . import binding, field, review, warp
from .observations import VERSION, need


def _validate(receipt, encoded_reply, *, mode, epoch, calib_id, build_id, digest):
    need(type(receipt) is review.Receipt and type(receipt.body) is bytes and
         type(receipt.grid) is bytes and type(digest) is str and
         len(receipt.body) < 262144 and digest == receipt.digest, "review_sha256")
    need(all(type(i) is int and 0 < i <= wire.MASK32 for i in (epoch, build_id)),
         "physical_build_id_or_epoch")
    need(type(encoded_reply) is bytes and len(encoded_reply) == 44, "grid_reply_length")
    decoder = getattr(field.codec(), "grid_reply", None)
    need(callable(decoder), "missing_grid_readback_codec")
    report = decoder(encoded_reply)
    need(type(report) is dict, "bad_grid_status")
    record = json.loads(receipt.body)
    entry = record["candidate"]
    need(entry["schema"] == VERSION and entry["simulated"] is False and
         entry["calib_id"] == 0 and entry["registered"] is False and
         entry["raw_epoch"] == 1 and type(entry["swap"]) is bool and
         type(entry["sensor_mode"]) is int and entry["sensor_mode"] in (0, 1, 2, 3) and
         record["validation"]["heldout"] == 4, "invalid_physical_candidate")
    # MODE 2 and 3 overlap in the old timestamp tolerance. No conversion
    # from unbound old receipts, even if the CRC and installation match.
    if entry["sensor_mode"] >= 2 or "input_schema" in entry:
        binding.check_candidate(entry)
    warp.parse(receipt.grid)
    crc = crc32(receipt.grid)
    need(crc == entry["hardware"]["GRID_CRC"] == entry["warp"]["grid_crc32"] and
         sha256(receipt.grid).hexdigest() == entry["warp"]["grid_sha256"], "grid_receipt_bytes")
    ip, port = entry["peer"]
    expected = dict(profile=mode, installed=True, fault=False, sensor_mode=entry["sensor_mode"],
                    swap=entry["swap"], cfg_epoch=epoch, calib_id=calib_id, build_id=build_id,
                    measured_crc32=crc, node_bytes=warp.NODE_BYTES, acked_chunks=30,
                    source_ip=ip, port=port)
    for name, value in expected.items():
        need(type(report.get(name)) is type(value) and report[name] == value, "grid_status_" + name)
    return expected


def inspect_candidate(receipt, encoded_reply, *, expected_build_id, expected_epoch, review_sha256):
    """Match a zero-ID candidate ROM to the frozen grid, for audit only."""
    status = _validate(receipt, encoded_reply, mode="candidate", epoch=expected_epoch,
                       calib_id=0, build_id=expected_build_id, digest=review_sha256)
    return MappingProxyType(dict(status, review_sha256=review_sha256,
                                 registered=False, can_publish=False))


def bind_verified(profile, receipt, encoded_reply, *, expected_build_id, review_sha256):
    """Consume an independent hardware reply and the separately pinned metric profile."""
    need(type(profile) is wire.Profile, "metric_profile_required")
    report = _validate(receipt, encoded_reply, mode="metric", epoch=profile.cfg_epoch,
                       calib_id=profile.calib_id, build_id=expected_build_id, digest=review_sha256)
    return review.bind(profile, receipt, installed_crc32=report["measured_crc32"])
