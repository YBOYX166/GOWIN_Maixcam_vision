"""Local physical primitive checks using synthetic RAW, no pin access."""
from stage import MODELS
from verify import BOARD, OUT, HERE, OSS, IVL, check, run, verify


def main():
    verify("raw")
    with (OUT/"raw.gmii").open("rb") as wire, (OUT/"physical.mem").open("w", encoding="ascii") as rom:
        for frame in range(8):
            for k in (0,5039):
                wire.seek((frame*5040+k)*1402)
                packet = wire.read(1402)
                check(len(packet)==1402,"expired fixture")
                rom.write("".join(f"1{b:02x}\n" for b in packet)+"000\n"*12)
    for mode in ("lanes","pll"):
        executable = OUT/f"{mode}.vvp"
        extra = ["-DCHECK_PLL", MODELS/"GTP_GPLL.v", BOARD/"osh4_clocks_v20.v"] if mode=="pll" else []
        run([OSS/"bin/iverilog.exe","-g2012","-s","GRS_INST","-s","tb_phys",
             "-o",executable,*extra,HERE/"grs.sv",MODELS/"GTP_ODDR_E1.v",
             BOARD/"osh4_rgmii_v20.v",HERE/"tb_phys.sv"],IVL)
        run([OSS/"bin/vvp.exe",executable],IVL,limit=360)


if __name__=="__main__":
    main()
