"""Independent candidate ROM emitter and guard tests, no camera access."""
from binascii import crc_hqx
from struct import pack
from zlib import crc32

from command import request, reply, grid_request, grid_reply
from verify import BOARD, HERE, OUT, OSS, IVL, FPGA, check, run

GUARD = [BOARD/"osh4_grid_check_v20.v",
         *(FPGA/(name+".v") for name in ("crc16_ccitt","udp_packet_framer",
                                        "hd_grid_guard_v20","grid_commit_v9"))]


def stream(grid,epoch):
    check(len(grid)==29808 and 1<=epoch<=255,"HD grid length or epoch")
    packets=[]
    for start in range(0,len(grid),1024):
        part=grid[start:start+1024]
        body=pack("<HBBHH",0x55aa,16,epoch,start//1024,len(part))+part
        packets.append(body+pack("<H",crc_hqx(body,65535)))
    return b"".join(packets)


def image(data):
    return "".join(f"{b:02x}\n" for b in data).encode("ascii")


def source(path):
    check('"' not in path.as_posix(),"invalid ROM path")
    return f"""module osh4_grid_rom_v20(
    input wire clk,input wire [14:0] address,output reg [7:0] data
);
    (* syn_ramstyle="block_ram" *) reg [7:0] rom[0:30107];
    initial $readmemh("{path.as_posix()}",rom);
    always @(posedge clk)data<=rom[address];
endmodule
""".encode("ascii")


def fixture(bad=False):
    # A bounded synthetic warp, never an active camera grid.
    return b"".join(pack("<hhhh", x*256, y*248+176, x*256+16,
                         y*248+(196 if bad and x==0 and y==0 else 176))
                    for y in range(46) for x in range(81))


def check_case(mode):
    grid=fixture(mode=="outside")
    launch=stream(grid,2 if mode=="epoch" else 1)
    if mode=="crc":
        launch=launch[:30]+bytes([launch[30]^1])+launch[31:]
    expect=crc32(grid) ^ (mode=="rom")
    (OUT/"grid.mem").write_bytes(image(launch))
    (OUT/"query.mem").write_bytes(image(grid_request()+request(55)+request(54,"live")))
    exe=OUT/"grid.vvp"
    run([OSS/"bin/iverilog.exe","-g2012","-s","tb_grid",f"-Ptb_grid.EXPECT=32'h{expect:08x}",
         "-o",exe,*GUARD,BOARD/"osh4_control_v20.v",BOARD/"osh4_grid_boot_v20.v",HERE/"tb_grid.sv"],IVL)
    run([OSS/"bin/vvp.exe",exe],IVL)
    replies=(OUT/"grid.uart").read_bytes()
    check(len(replies)==132,"serial length")
    record=grid_reply(replies[:44])
    check(record["profile"]=="candidate" and not record["calib_id"] and
          record["swap"] and record["sensor_mode"]==2 and record["build_id"]==0x86a34430 and
          record["installed"]==(mode=="ok") and record["fault"]==(mode!="ok"),"grid status")
    if mode=="ok":
        check(record["node_bytes"]==29808 and record["acked_chunks"]==30 and
              record["measured_crc32"]==expect, "incomplete candidate")
    for i in (44,88):
        receipt=reply(replies[i:i+44])
        check(not receipt["accepted"] and receipt["code"]=="wrong_profile" and
              receipt["session_id"]==0 and not receipt["live"], "escape from commissioning")
    print("PASS",mode,flush=True)


if __name__=="__main__":
    check(OUT.resolve()==OUT,"unexpected output alias")
    OUT.mkdir(exist_ok=True,parents=True)
    for case in ("ok","outside","epoch","crc","rom"):
        check_case(case)
