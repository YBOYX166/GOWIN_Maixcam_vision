"""Separate pre-commit gaps from unreceived frames without filling any holes.

The unprotected A539 word can localize a missing observation but is never a
replacement for C1, D1, a validated OSC9/OSR frame or the published gates.
No sockets, ports, photos or saved points.
"""
import argparse
from collections import Counter
from pathlib import Path
import re

from dev_roll import require, save, read, OUT
from dev_pixels import get, sha, RESULTS
import panel_watch

MASK = 0xffffffff


def cross(first, last, received, c1, d1, pairs=None):
    n = ((last-first)&MASK)+1
    require(1 < n <= 50000, "unexpected bounded span")
    domain = set(range(n))
    def position(seq):
        require(type(seq) is int and 0<=seq<=MASK,"invalid ID")
        return (seq-first)&MASK
    def slots(ids):
        data = [position(i) for i in ids]
        data = [x for x in data if x<n]
        require(len(set(data))==len(data) and data==sorted(data),"duplicate or reversed counter")
        return set(data)
    a,b,rx = slots(c1),slots(d1),slots(received)
    both = a&b
    missing = domain-(a|b)
    dropped = domain-rx
    out = dict(span=n,missing_both=len(missing),one_witness=len(a^b),
               both_witnessed=len(both),received=len(rx),missing_rx=len(dropped),
               no_rx_or_witness=len(dropped&missing),both_no_rx=len(both&dropped),
               one_no_rx=len((a^b)&dropped),rx_without_both=len(rx-both),
               paired_diagnostic=None,qualified=False)
    require(out["missing_rx"]==sum(out[k] for k in ("no_rx_or_witness","both_no_rx","one_no_rx")),
            "incomplete decomposition")
    if pairs is None:
        return out
    for row in pairs:
        require(len(row)==7 and all(type(x) is int for x in row)
                and -(1<<31)<=row[1]<(1<<31) and -32768<=row[2]<32768
                and 0<=row[3]<65536 and 0<=row[4]<=MASK
                and all(0<=x<256 for x in row[5:]), "bad A539 word")
    active = slots(row[0] for row in pairs)
    values = {position(r[0]):r for r in pairs if position(r[0])<n}
    # Bound counters conservatively. Retain jumps as inconsistent evidence.
    by_lag, changes, stale = Counter(), Counter(), Counter()
    edges=0
    for i in sorted(active):
        if i+1 not in active:
            continue
        edges+=1
        diff=(values[i+1][4]-values[i][4])&MASK
        delta=(values[i+1][3]-values[i][3])&65535
        if diff: changes[i]=diff
        if delta: stale[i]=delta
        # A539 samples the accumulated counter at the pair event. Attribute
        # no single cause. Compare its change to a nearby gap in C1 and D1.
        if diff:
            offsets=[u for u in (0,1,-1,2,-2) if i-u in missing]
            by_lag[str(offsets[0]) if len(offsets)==1 else
                   ("ambiguous" if offsets else "unmatched")]+=1
    status = dict(samples=len(active),continuous=(active==domain),edges=edges,
        diagnostic_only=True,common_gap_with_pair=len(missing&active),
        absent_at_all_sources=len((dropped&missing)-active),crc_available=False,
        drop_counter_delta=sum(changes.values()),drop_steps=len(changes),
        stale_counter_delta=sum(stale.values()),stale_steps=len(stale),
        counter_suspect=any(v>2 for v in changes.values()) or any(v>4 for v in stale.values()),
        drop_lag_vs_missing=dict(by_lag),
        same_step_gaps=len(set(changes)&missing),
        two_step_gaps=sum(i in changes or i+1 in changes for i in missing),
        max_abs_phase_cycles=max((abs(x[1]) for x in values.values()),default=None),
        unhealthy=sum(not (r[5]&8) or bool(r[6]) for r in values.values()),
        gap_health_low=sum(not (values[i][5]&8) or bool(values[i][6]) for i in (missing&active)),
        link_low=sum(not(r[5]&128) for r in values.values()))
    out["paired_diagnostic"]=status
    return out


def inspect(name):
    require(re.fullmatch(r"chain_\d{8}_\d{6}_\d{6}\.json",name), "chain ID")
    chain=read(name)
    station=chain["station"]
    require(re.fullmatch(r"contest_\d{8}_\d{6}_\d{6}",station), "station ID")
    dest=RESULTS/station
    require(dest.resolve(strict=True)==dest and sha(dest/"summary.json")==chain["station_proof"]
            and sha(dest/"trace.json")==get(dest/"summary.json")["trace"]
            and sha(dest/"start.json")==chain["start"] and chain["panel"], "station evidence")
    panel=read(chain["panel"])
    require(sha(OUT/chain["panel"])==chain["panel_sha"],"panel digest")
    panel_watch.load(chain["panel"],station,chain["browser"])
    received = [r[1] for r in get(dest/"trace.json")["rx"]]
    pairs=panel.get("unscored_pairs")
    if pairs is not None:
        require(0<len(pairs)<=panel["counts"].get("unscored",0),"unscored counter drift")
    result=[]
    for view in chain["measured"]:
        f = view["exposure_flow"]
        row=cross(f["first"],f["last"],received,panel["c1"],panel["d1"],pairs)
        require(row["span"]==f["span"] and row["received"]==f["accepted"]
                and row["both_witnessed"]==f["uart_common"] and row["both_no_rx"]==f["uart_unreceived"]
                and row["missing_rx"]==f["missing_before_accept"], "source counters disagree")
        row["view"]=view["view"]
        result.append(row)
        print(view["view"],row)
    return dict(chain=name,sha=sha(OUT/name),rows=result)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("chain",nargs="+")
    results=[inspect(name) for name in p.parse_args().chain]
    save("pair_cross",dict(inputs=results,diagnostic=True,images=False,source=sha(Path(__file__))))
