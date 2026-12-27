"""Short bit-level check, isolated from all PDS inputs."""
from hashlib import sha256
import os
from pathlib import Path
import subprocess
from struct import unpack
from zlib import crc32
from reference import HERE, OUT, ROOT, w, np, generate


def run():
    OUT.mkdir(exist_ok=True,parents=True)
    oss = Path(os.environ.get("PG200_OSS", "D:/cerc01/oss-cad-suite"))
    src = ROOT / "hardware/pds_board_vga64/contest_v20"
    env = dict(os.environ,TEMP=str(OUT),TMP=str(OUT),TMPDIR=str(OUT),
               PATH=os.pathsep.join([str(oss/"lib"),str(oss/"bin"),os.environ["PATH"]]))
    files = [src.parent/"contest_v9/contest_crc_v9.v", src/"osh4_crc40_v20.v",
             src/"compact/ohx1_history_v20.v", HERE/"tb_ohx1.sv"]
    subprocess.run([oss/"bin/iverilog.exe","-g2012","-Wall","-s","tb_ohx1","-o","check.vvp",
                    *files],env=env,cwd=OUT,timeout=15,check=True)
    words = np.empty((24,1280),w.DTYPE)
    r = np.random.default_rng(56211)
    words.view("u1")[:] = r.integers(0,256,(24,1280*7),dtype="u1")
    words["conf"] = np.arange(1280,dtype="u1")
    words["disp_q"] %= 6144
    words["disp_q"][:,0::7] = 0
    words["disp_q"][:,1::7] = 65535
    words["disp_q"][:,2::7] = 6143
    words["disp_q"][:,3::7] = 1
    (OUT/"stimulus.hex").write_text("".join(v[::-1].tobytes().hex()+"\n"
        for v in words.view("u1").reshape(-1,7)),"ascii")
    expected = b"".join(generate(words,profile=w.Profile(0x08090a0b,20,0x12345678,True),
        seq=2,tick=0xabcdef1256fedc00,dt=-19,ll=864,lr=863,grid=0x750a0c44,burst=581,
        slot=5,age=647333))
    job = subprocess.run([oss/"bin/vvp.exe","check.vvp"],cwd=OUT,env=env,
                         stdout=subprocess.PIPE,text=True,timeout=30)
    print(job.stdout.rstrip())
    job.check_returncode()
    actual = (OUT/"actual.bin").read_bytes()
    if actual != expected:
        k = next((i for i,(x,y) in enumerate(zip(actual,expected)) if x!=y),min(len(actual),len(expected)))
        raise AssertionError((divmod(k,w.LENGTH),actual[k:k+20].hex(),expected[k:k+20].hex()))
    print(f"PASS packets={len(actual)//1348} bytes={len(actual)} sha256={sha256(actual).hexdigest()}")
    selected = b"".join(actual[k*1348:(k+1)*1348] for k in (0,1,2,3,4,31,32,64,65))
    (OUT/"selected.hex").write_text("".join(f"{v:02x}\n" for v in selected),"ascii")
    subprocess.run([oss/"bin/iverilog.exe","-g2012","-s","tb_tx","-o","gmii.vvp",
                    src/"osh4_mux_v20.v",src/"compact/ohx1_tx_v20.v",HERE/"tb_tx.sv"],
                   env=env,cwd=OUT,timeout=15,check=True)
    subprocess.run([oss/"bin/vvp.exe","gmii.vvp"],env=env,cwd=OUT,timeout=30,check=True)
    stream = (OUT/"gmii.bin").read_bytes()
    packets = [stream[i:i+1402] for i in range(0,len(stream),1402) if stream[i+94]&2]
    if len(packets)!=9 or b"".join(p[50:-4] for p in packets)!=selected:
        raise AssertionError("GMII byte mismatch")
    for p in packets:
        checksum = sum(unpack(">10H",p[22:42]))
        while checksum>>16:
            checksum = (checksum&65535)+(checksum>>16)
        if (checksum!=65535 or p[:8]!=b"\x55"*7+b"\xd5" or
                unpack(">2I4H",p[34:50])!=(0xc0000201,0xc0000202,52010,52010,1356,0) or
                crc32(p[8:-4])!=int.from_bytes(p[-4:],"little")):
            raise AssertionError("wire checksum or header")
    print("PASS 9/9 IPv4 UDP FCS, application bytes preserved")


if __name__ == "__main__":
    run()
