"""Digital-only insertion study at the two Guard42 DVP input pins.

No build recipe. The returned bytes require pin42_front.v in simulation.
Only known input fragments are authenticated, not the entire parent project.
"""
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / ".sim_out/v19"
PARENT = "osr3_guard42_20261227_032309_436737_s1"
EXPECTED = {
    "camera_lines_v9.v": "5402a0d1947becb73129ad1072b5893760dff3bf6acb7370a9acfe0455a27b4d",
    "pair_timestamp_v6.v": "71e1b840e483e1e2113125b46ee0023fcf4b78b19a5bbd4317693f9582b503a0",
    "contest_board_v9.v": "4151361cbd809c9f70418eaf1588cc254f3ed5e1f4c2e941699c798d33700221",
    "contest_path_v9.v": "40121f6162e48f4aa3326478a0cb9b73c436c7d30a0cb236b5d5de9cf181e46f",
    "line_pair_v9.v": "2714d671c2cb54339a322f9a1fdf477ef36bf4bea4c5732f0626634febc32eea",
    "pair_boundary_v9.v": "2eaba2d9e90c655eb08be938f599072a5ab45ffc7a90db3207c4304a60a309aa",
    "io_clocks_v8.v": "0c1d96d90411f7a53614c33dbf09ac2432f365bd5e8433f09ba76a74572026e1",
    "vts_servo_fine_v9.v": "8ae45c1de0786bb0c3262dd1b4f46e24e1a3c384a217a3f7de18cb7564185288",
}


def checked(name, source):
    if type(source) is not bytes or sha256(source).hexdigest() != EXPECTED[name]:
        raise ValueError("unexpected pin42 parent " + name)
    return source


def load():
    source = OUT / PARENT / "src"
    return {name: checked(name, (source / name).read_bytes()) for name in EXPECTED}


def one(data, before, after):
    if data.count(before) != 1:
        raise ValueError("missing or ambiguous DVP anchor")
    return data.replace(before, after)


def transform(original: bytes) -> bytes:
    """Insert two stages at the path boundary, one per independent eye."""
    path = checked("contest_path_v9.v", original)
    anchor = b"    camera_lines_v9 cam_a("
    extra = b"""    wire qv1,qh1,qv2,qh2;
    wire [7:0] qd1,qd2;
    pin42_front #(.DATA_BITS(8)) pins_a(pc1,cr1,vs1,h1,din1,qv1,qh1,qd1);
    pin42_front #(.DATA_BITS(8)) pins_b(pc2,cr2,vs2,h2,din2,qv2,qh2,qd2);
"""
    for j, suffix in enumerate(("a", "b"), 1):
        prefix = f"camera_lines_v9 cam_{suffix}(pc{j},cr{j},".encode()
        path = one(path, prefix + f"vs{j},h{j},din{j},".encode(),
                   prefix + f"qv{j},qh{j},qd{j},".encode())
    if b"\r\n" in original:
        extra = extra.replace(b"\n", b"\r\n")
    return one(path, anchor, extra + anchor)


def region(data, first, stop):
    if data.count(first) != 1 or data.count(stop) != 1 or data.index(first) >= data.index(stop):
        raise ValueError("ambiguous study region")
    return data[data.index(first):data.index(stop)]


def link(files, candidate):
    """Simulate the actual camera statements and timestamp instance only.

    Downstream pair_boundary and line_pair are unchanged modules. Their
    surrounding top-level handshakes use an explicit deterministic short sink.
    """
    board = checked("contest_board_v9.v", files["contest_board_v9.v"])
    path = checked("contest_path_v9.v", files["contest_path_v9.v"])
    if candidate:
        path = transform(path)
    fragment = region(path, b"    reset_v8 rc1(", b"    wire [7:0] raw_l=")
    stamp = region(board, b"    pair_timestamp_v6 #", b"    wire line_ok =")
    template = (HERE / "pin42_link.svh").read_bytes()
    template = one(template, b"PIN42_LINK", b"pin42_candidate" if candidate else b"pin42_reference")
    template = one(template, b"    // DVP_FRAGMENT", fragment)
    return one(template, b"    // TIMESTAMP_FRAGMENT", stamp)


if __name__ == "__main__":
    parent = load()
    new = transform(parent["contest_path_v9.v"])
    print("simulation only", PARENT, sha256(new).hexdigest())
