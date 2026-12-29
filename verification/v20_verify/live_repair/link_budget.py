"""Arithmetic only. No file, device, FPGA tool or network access.

Sources: docs/V20_HD_STREAM.md sections 1 and 3, docs/V20_BURST.md on
the 94.4 MHz mode and arbitration, docs/V20_COMPACT.md sections 2 and 3.
Default 276 LIVE exposures match the 3 x 92 sensitivity example. Override
that count to include any additional positioning or measurement time.

The proposed code appends g full UDP packets with group IDs 0 through g-1.
Original and parity ordinals therefore repeat the same residue order. Any
one run of <= g erasures in that ordered LIVE stream hits each group at
most once. At g+1 the last g originals and first parity lose group 0 twice.
This guarantee does not extend to OHX1 or to multiple bursts.
"""
from argparse import ArgumentParser
from decimal import Decimal, localcontext
from fractions import Fraction
from math import ceil
import json


FPS = Fraction(94_400_000, 3024 * 750)
MAC = 125_000_000
CORE = 54_000_000
BODY = 1280
UDP = 64 + BODY + 4
GMII = 8 + 14 + 20 + 8 + UDP + 4
WIRE = GMII + 12
SERVICE = GMII + 16  # observed minimum start spacing, not a guaranteed schedule
LIVE = 1800
HISTORY = 192
STOPS, STILL, STRIPES, WORDS = 3, 8, 60, 32
PER_STOP = STILL * STRIPES * (WORDS+1)
DEFAULT_LOSS = tuple(map(Decimal, ("1e-6", "1e-5", "1e-4", "1e-3")))


def display(x):
    """Only the JSON presentation rounds the exact rational rate calculations."""
    return float(round(x, 9))


def load(packets, hz=FPS):
    pps = packets * hz
    return dict(packets_per_s=display(pps), udp_MB_s=display(pps*UDP/10**6),
                wire_Mbit_s=display(pps*WIRE*8/10**6),
                minimum_service_equivalent_Mbit_s=display(pps*SERVICE*8/10**6))


def probability(p, groups, frames):
    """Independent packet erasures, including each parity packet.

    k data plus one parity succeeds with zero or one erasure:
      (1-p)^(k+1) + (k+1)*p*(1-p)^k = (1-p)^k * (1+k*p).
    No retry, control loss, timeout, duplication, corruption or geometry model.
    Decimal strings avoid turning very small probabilities into binary zero.
    """
    if not p.is_finite() or not 0 <= p <= 1:
        raise ValueError("loss probability outside [0,1]")
    with localcontext() as ctx:
        ctx.prec = 50
        q = 1-p

        def stripe(k):
            return q**k * (1+k*p)

        old = q**(LIVE*frames)
        one = stripe(LIVE//groups)**groups
        new = one**frames
        ohx = stripe(WORDS)**(STOPS*STILL*STRIPES)
        values = dict(loss=p, live_legacy=old, live_protected_per_frame=one,
                      live_protected=new, ohx1=ohx, legacy_and_ohx1=old*ohx,
                      protected_and_ohx1=new*ohx, failure_protected_and_ohx1=1-new*ohx)
        return {key: format(value, ".16g") for key, value in values.items()}


def budget(groups=30, frames=276, losses=DEFAULT_LOSS):
    if not 1 <= groups <= LIVE or LIVE % groups:
        raise ValueError("groups must be a positive divisor of 1800")
    if frames < STOPS * (STILL + ceil(Fraction(PER_STOP, HISTORY))):
        raise ValueError("not enough periods for three full capture/replay batches")
    full = LIVE + groups + HISTORY
    average = LIVE + groups + Fraction(STOPS*PER_STOP, frames)
    frame_cycles = MAC/FPS
    room = frame_cycles-full*SERVICE
    us = Fraction(10**6, MAC)
    slot_us = Fraction(512*10**6, CORE)
    tail = groups * SERVICE * us
    # If valid pixels arrive without a gap at 54 MHz, a 512-pixel
    # LIVE slot is generated faster than a MAC packet can be retired.
    return dict(
        arithmetic_only=True, board_verified=False, rate_guaranteed=False,
        mode=dict(sensor_Hz=str(FPS), frames_per_s=display(FPS),
                  period_ms=display(1000/FPS), mac_Hz=MAC, udp_bytes=UDP,
                  gmii_bytes=GMII, wire_cycles=WIRE, minimum_service_cycles=SERVICE),
        layout=dict(live_data=LIVE, groups=groups, data_per_group=LIVE//groups,
                    parity_per_group=1, live_plus_parity=LIVE+groups,
                    full_with_ohx1=full, accumulator_bytes=groups*BODY,
                    one_ordered_live_burst_limit=groups,
                    first_failing_live_interval_inclusive=[LIVE-groups, LIVE],
                    mixed_burst_counterexample="OHX1[0], nine LIVE, OHX1[1]"),
        three_stops=dict(live_frames=frames, ohx1_frames=STOPS*STILL,
                         total_ohx1_packets=STOPS*PER_STOP,
                         replay_quota_periods_per_stop=ceil(Fraction(PER_STOP, HISTORY)),
                         total_datagrams=(LIVE+groups)*frames+STOPS*PER_STOP),
        rates=dict(legacy_full=load(LIVE+HISTORY), parity_only=load(groups),
                   protected_live=load(LIVE+groups), protected_mixed_mean=load(average),
                   protected_mixed_full=load(full), protected_mixed_at_42Hz=load(full, Fraction(42)),
                   protected_full_period_shorter_by_0p6pct=load(full, FPS/Fraction(994, 1000))),
        optimistic_service=dict(
            peak_packets_per_s=display(Fraction(MAC, SERVICE)),
            full_quota_frame_ms=display(full*SERVICE*us/1000),
            full_quota_max_fps=display(Fraction(MAC, full*SERVICE)),
            slack_us=display(room*us), slack_percent=display(100*room/frame_cycles),
            whole_packet_spares=int(frame_cycles//SERVICE)-full,
            max_mean_start_spacing_cycles=display(frame_cycles/full)),
        tail=dict(incremental_min_us=display(tail),
                  required_last_data_to_next_first_start_us=display((groups+1)*SERVICE*us),
                  with_two_pending_ohx1_us=display((groups+3)*SERVICE*us),
                  continuous_core_slot_us=display(slot_us),
                  slots_generated_if_tail_overlaps_continuous_core=display(tail/slot_us),
                  empty_16_slots_us=display(16*slot_us),
                  four_free_slots_us=display(4*slot_us)),
        independent_erasure_model=[probability(p, groups, frames) for p in losses])


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--groups", type=int, default=30)
    parser.add_argument("--live-frames", type=int, default=276)
    parser.add_argument("--loss", type=Decimal, nargs="+", default=DEFAULT_LOSS)
    opts = parser.parse_args()
    try:
        result = budget(opts.groups, opts.live_frames, opts.loss)
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(result, allow_nan=False, indent=2))
