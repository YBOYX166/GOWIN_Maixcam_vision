"""Generate a passive camera/row overlay in scratch, never a project or bitstream."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
BOARD = HERE.parents[1]
ROOT = BOARD.parents[1]
OUT = ROOT / ".sim_out/v20/dvp_guard"
SNAPSHOT = ROOT / ".sim_out/v19/mix42_20261227_060202_087310_s1/src"
PINS = {
    "camera_lines_v9.v": "4b7dbbcd325f4870f924e244cf25ab2ebb975afc65fefb7b7add6306501723bd",
    "line_pair_v9.v": "1d5e7187e7bc137e5aced3e8e3dfee155fefab8e96231d17e0b9d40e58a24129",
    "contest_path_v9.v": "014cbaa6a33f061717996d0eb4721515a45de31c04e97b638d391fa2b4c0f6ce",
    "contest_board_v9.v": "4151361cbd809c9f70418eaf1588cc254f3ed5e1f4c2e941699c798d33700221",
    "pair_boundary_v9.v": "3e6c0139f4a5565e8e97ce8fb615a7e03a97c0a4e4bce3c3b9997980fdf15544",
    "latency_uart_v9.v": "969550f2cb7675958685abd001efa5a3b77861eecff354e93942b5191771adab",
    "uart_tx_8n2.v": "baa1b8b518e10858f1699ad5d0710a0ae5f7c9dabf5e6bf5f7fabea75977c0cc",
}


def source(folder, name):
    text = (folder / name).read_text(encoding="utf-8-sig")
    if sha256(text.encode()).hexdigest() != PINS[name]:
        raise ValueError(f"Unreviewed input {folder / name}. Review before changing the digest.")
    return text


def once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Expected one occurrence of {old!r}")
    return text.replace(old, new)


def emit(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8", newline="\n")
    return path


def modules():
    # No duplicated FIFO control, pixel conversion, or decision logic.
    base = BOARD / "depth_v9"
    eye = source(base, "camera_lines_v9.v")
    for old, new in (
        ("module camera_lines_v9", "module dvp_tagged_lines_v20"),
        ("output reg [7:0] luma", "output reg [7:0] luma,output wire [31:0] detail"),
        ("reg [43:0] desc", "reg [75:0] desc"),
        ("reg [43:0] tag", "reg [75:0] tag"),
        ("    wire push=", """    wire [31:0] snapshot;
    dvp_row_diag_v20 #(.W(W),.H(H)) diag(
        pclk,reset,frame,seen,vsync,href,h1,half,poison,full,x,y,snapshot);
    wire push="""),
        ("desc[wslot]<={count,", "desc[wslot]<={snapshot,count,"),
        ("assign {sequence_id,row,ending,bad}", "assign {detail,sequence_id,row,ending,bad}"),
    ):
        eye = once(eye, old, new)
    pair = source(base, "line_pair_v9.v")
    pair = once(pair, "module line_pair_v9", "module dvp_tagged_pair_v20")
    pair = once(pair, "output reg [7:0] fault", """output reg [7:0] fault,
    output wire [19:0] position,output wire [15:0] cause""")
    pair = once(pair, "endmodule", """    // Read the actual pre-abort terms rather than reconstructing them later.
    assign position={sent ? H[9:0] : y,x};
    assign cause={drained,retired,sent,rv && rf!=rref,lv && lf!=lref,
        rv && rb,lv && lb,rv && re,lv && le,rv,lv,
        core_error,timed_out,next_event,malformed,!allow};
endmodule""")
    return [
        emit(OUT / "rtl/dvp_tagged_lines_v20.v", eye),
        emit(OUT / "rtl/dvp_tagged_pair_v20.v", pair),
        HERE / "dvp_row_diag_v20.v",
        HERE / "dvp_camera_v20.v",
        HERE / "dvp_abort_v20.v",
        HERE.parent / "timing/osh4_dvp_io_v20.v",
    ]


def overlay(mode, folder=SNAPSHOT):
    if mode not in (0, 1, 2):
        raise ValueError("mode must be 0, 1, or 2")
    folder = Path(folder).resolve()
    original = {name: source(folder, name) for name in PINS}
    path, board = original["contest_path_v9.v"], original["contest_board_v9.v"]
    uart = original["latency_uart_v9.v"]
    files = []
    if mode:
        files = modules()
        path = once(path, "output wire [175:0] region\n", """output wire [175:0] region,
    output wire dvp_event,output wire [175:0] dvp_packet
""")
        path = once(path, "    wire [7:0] a,b;", """    wire [7:0] a,b;
    wire [31:0] dvp_a,dvp_b;
    wire [19:0] dvp_position;
    wire [15:0] dvp_cause;""")
        for eye, last in (("a", "le,lb,a"), ("b", "re,rb,b")):
            path = once(path, f"camera_lines_v9 cam_{eye}(",
                        f"dvp_camera_v20 #(.REGISTERED({mode-1})) cam_{eye}(")
            path = once(path, f"{last});", f"{last},dvp_{eye});")
        path = once(path, "line_pair_v9 rows(", "dvp_tagged_pair_v20 rows(")
        path = once(path, "current_id,ok,lost,active,faults);", """current_id,ok,lost,active,faults,dvp_position,dvp_cause);
    // axis_fault is registered in axial_support_v11. Keep its triggering
    // sample, including FFFF/conf[0], rather than the following pixel.
    wire [4:0] dvp_sample={v,v && first,v && last,v && confidence[0],v && q==16'hffff};
    reg [4:0] dvp_previous;
    always @(posedge clk) if(rst)dvp_previous<=0;else dvp_previous<=dvp_sample;
    wire [15:0] dvp_core={axis_fault ? dvp_previous : dvp_sample,
        axis_fault,raw_failed,drops!=drops_at_start,failed,v && q>=6144 && q!=16'hffff,
        v && !identity_ok,done!=count_at_start && !identity_ok,join_errors};
    dvp_abort_v20 abort_tap(.clk(clk),.rst(rst),.cancel(cancel),.id(current_id),
        .left(dvp_a),.right(dvp_b),.position(dvp_position),.cause(dvp_cause),
        .core_detail(dvp_core),.event_valid(dvp_event),.event_data(dvp_packet),
        .first_valid(),.first_data(),.abort_count());""")
        board = once(board, "    contest_path_v9 engine(", """    wire dvp_event;
    wire [175:0] dvp_packet;
    contest_path_v9 engine(""")
        board = once(board, "new_g,meter_info,region);", "new_g,meter_info,region,dvp_event,dvp_packet);")
        board = once(board, "region,query_reply,guard_frame,query_ready);",
                     "region,query_reply,guard_frame,query_ready,dvp_event,dvp_packet);")
        # HD guard accepts a command *before* its registered reply pulse.
        # Sharing its q_ready mailbox could lose that reply. Use a separate
        # slot, selected only when every original source is idle.
        uart = once(uart, "output wire q_ready\n", """output wire q_ready,
    input wire dvp_event,input wire [175:0] dvp_packet
""")
        uart = once(uart, "    uart_tx_8n2 sender", """    wire dvp_pending,dvp_overrun;
    wire [175:0] dvp_data;
    wire dvp_ready=taking_reply && !have_reply && !have_camera && !have_region &&
        !have_query && !q_valid && !sample && !valid && !committed && !camera_valid;
    dvp_uart_slot_v20 dvp_slot(clk,rst,dvp_event,dvp_packet,dvp_ready,
        dvp_pending,dvp_data,dvp_overrun);
    uart_tx_8n2 sender""")
        old = "stream<=diagnostic;left<=22;tail<=2;out_crc<=16'hffff;have_query<=0;"
        uart = once(uart, old, old + """
            end else if(dvp_ready && dvp_pending)begin
                stream<=dvp_data;left<=22;tail<=2;out_crc<=16'hffff;""")
    dest = OUT / f"overlay_{mode}"
    files += [emit(dest / "latency_uart_v9.v", uart), emit(dest / "contest_path_v9.v", path),
              emit(dest / "contest_board_v9.v", board)]
    emit(dest / "overlay.f", "".join(f'{p.as_posix()}\n' for p in files))
    return files


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--mode", type=int, choices=(0, 1, 2), help="0 original, 1 diagnostic, 2 registered")
    cli.add_argument("--snapshot", type=Path, default=SNAPSHOT)
    args = cli.parse_args()
    result = modules() if args.mode is None else overlay(args.mode, args.snapshot)
    for item in result:
        print(item.relative_to(ROOT))
