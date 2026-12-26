"""Cross-check the staged queue, storage miter, full wire TX and real native decoder.

This tool can only inspect software/RTL evidence. It cannot create a timing
receipt, select a trial, program a device, or open the board interface.
"""
import argparse
import json
from pathlib import Path

from dev_roll import OUT, require, save, read
from dev_pixels import sha
import bank42_source as bank
import bank42_equiv as miter
import board19_osr3_gate as gate
import board19_osr3_stage as stage
import osr3_handoff as host


def crosscheck(assembly, equivalence, rtl, decoder):
    """The clocking, capacity and decoder map must belong to one byte stream."""
    require(assembly["hdl"][stage.QUEUE] == equivalence["candidate"] == bank.CANDIDATE
            and equivalence["original"] == bank.ORIGINAL, "unpaired queue")
    require(equivalence["capacity"] == 32 and equivalence["resident_pairs"] == 32*144
            and not equivalence["full_frame"] and equivalence["seeded_tail"]
            and equivalence["capacity_overruns"] == 1, "insufficient miter coverage")
    require(decoder["sources"] == [rtl["sources"], rtl["tools"]]
            and rtl["sources"][stage.QUEUE] == bank.CANDIDATE, "different GMII inputs")
    require(decoder["synthetic"] and not decoder["physical"] and rtl["full"]
            and decoder["committed"] == rtl["commits"] == 1 and not rtl["nominal_overruns"]
            and decoder["raw_bytes"] == rtl["raw_bytes"] == 640*480*7
            and decoder["received"] == rtl["packets"] == assembly["packet_count"] == 1067
            and decoder["xyz_slots"] == assembly["xyz_slots"] == 12792
            and assembly["pairs_per_slot"] == 144 and assembly["tail_pairs"] == 96
            and assembly["slot_ticks"] == 2592 and assembly["high_water"] == 26,
            "full frame or pacing mismatch")


def collect(project_name, equivalence_name, tx_name, host_name):
    project = stage.run_path(project_name)
    assembly = stage.verify(project)
    tools = stage.tool_check(project)
    eq = miter.inspect(OUT/equivalence_name)
    transaction = gate.transaction(project, tx_name)
    path = OUT/tx_name/"report.json"
    rtl = json.loads(path.read_bytes())
    decoder, _ = host.inspect(host_name, replay=True)
    binding = read(host_name)
    crosscheck(assembly, eq, rtl, decoder)
    require(sha(path) == transaction["receipt"] and stage.verify(project) == assembly
            and stage.tool_check(project) == tools, "concurrent change")
    return dict(project=project_name, queue=bank.CANDIDATE, stage_sha=sha(project/"assembly.json"),
                tools=tools, miter=equivalence_name, miter_sha=sha(OUT/equivalence_name/"report.json"),
                transaction=transaction, bridge=binding["bridge"], bridge_sha=binding["bridge_sha"],
                host=host_name, host_sha=sha(OUT/host_name),
                gmii_packets=rtl["total_gmii_packets"], xyz_slots=decoder["xyz_slots"],
                raw_bytes=decoder["raw_bytes"], synthetic=True, physical=False,
                hardware_qualification=False, audit=sha(Path(__file__)))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--record",nargs=4,metavar=("PROJECT","MITER","TX","HOST"))
    mode.add_argument("--verify")
    args=parser.parse_args()
    if args.record:
        save("bank42_audit",collect(*args.record))
    else:
        require(args.verify.startswith("bank42_audit_"),"unexpected input")
        old=read(args.verify)
        current=collect(old["project"],old["miter"],old["transaction"]["run"],old["host"])
        require(old==current, "stale bank42 audit")
        print("PASS banked queue, dual-clock miter, full GMII and native delivery",current["queue"])
