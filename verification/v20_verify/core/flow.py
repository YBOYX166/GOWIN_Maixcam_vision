"""Latency and wire budget of the verified four-clock GMII traces."""
from math import isfinite
from run import require

WIDTH, HEIGHT = 1280, 720
PIXELS = WIDTH * HEIGHT
LIVE, STILL = 1800, 5040
SIZE, PAYLOAD = 1402, 1280
GMII = 125_000_000
MASTER_HZ = {"joint": 94_500_000_000, "warp_test": 3_186_000_000_000,
             "rgb_test": 3_186_000_000_000, "cal30_test": 108_000_000_000,
             "tail_test": 5_319_000_000_000, "y8_test": 1_998_000_000_000,
             "planes_rgb": 3_186_000_000_000}


def first_last(name, receipt):
    rate = receipt["nominal_fps"]
    master = MASTER_HZ[name]
    period = round(master/rate)
    mac = master//GMII
    require(isfinite(rate) and master == GMII*mac and abs(period*rate/master-1)<1e-12, "timebase")
    observed_gap = receipt["minimum_ifg"]
    require(12 <= observed_gap <= 16, "unexpected MAC implementation")
    wire_size = SIZE + observed_gap
    # link rate includes preamble, app and Ethernet CRCs, plus the observed
    # minimum gap between packets. Intra-frame idle time is separate.
    def bandwidth(bytes_per_frame):
        return bytes_per_frame*8*rate/1e6

    first, last, margin = [], [], []
    for result, cycle in zip(receipt["wire"], receipt["cycles"]):
        if not result["terminal"]:
            continue
        # The rising edge at tick 13 is the first left-eye VSYNC sampled by
        # the driver. This fixture never swaps the two cameras.
        arrival = 13+(cycle["frame"]-1)*period
        a = result["first_packet"] - arrival
        b = result["last_packet"] + SIZE*mac - arrival
        latency = cycle["latency"]/27_000_000
        # Terminal packet cannot be released prior to commit. Timestamps
        # supplied to the RTL have already crossed the VSYNC synchronizer.
        require(0 < a < b and 0 <= b/master-latency < .001,
                f"inconsistent {name} transport timing")
        first.append(a*1000/master)
        last.append(b*1000/master)
        margin.append((b/master-latency)*1e6)
    require(len(first) == 4 and LIVE*PAYLOAD*2 == PIXELS*5 and STILL*PAYLOAD == PIXELS*7,
            "frame roster")
    # Equally spaced good exposures plus one lost frame. Long-run limits
    # ignore burst drops and nonuniform camera periods.
    minimum = 30 if name == "cal30_test" else 40
    return dict(complete=4, intentionally_rejected=1,
                first_packet_ms=[min(first), max(first)], last_byte_ms=[min(last), max(last)],
                vs_commit_to_last_us=[min(margin), max(margin)],
                payload_mbit_s=bandwidth(LIVE*PAYLOAD),
                wire_mbit_s=bandwidth(LIVE*wire_size),
                still_wire_mbit_s=bandwidth(STILL*wire_size),
                live_max_fps_from_ifg=GMII/(LIVE*wire_size),
                still_max_fps_from_ifg=GMII/(STILL*wire_size),
                still_capture_bytes_8=8*PIXELS*7, ddr_capture_mbytes_s=PIXELS*7*rate/1e6,
                playback_8_floor_ms=8000*STILL*wire_size/GMII,
                loss_budget_percent=100*(1-minimum/rate),
                physical_latency_ms=None)
