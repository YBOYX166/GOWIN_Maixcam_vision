"""Read the actual synthesized OSH4 ROM through local Pango primitives.

Only the diagnostic timing workload is accepted. All generated netlist
fragments remain in the ignored simulation tree. No bitstream or board I/O.
"""
from argparse import ArgumentParser
from binascii import crc_hqx
from collections import Counter
import json
from pathlib import Path
import re
from struct import unpack_from
import subprocess
from zlib import crc32

from lab_timing import inspect_lab
from stage import digest,put,TOP,MODELS
from verify import HERE, OUT, OSS, IVL,check
from report import hashfile


def extract(source):
    data=[]
    active=False
    with source.open("rb") as src:
        for line in src:
            if not active and re.match(rb"module osh4_grid_rom_v20\b",line):
                check(not data,"multiple ROM instances")
                active=True
            if active:
                data.append(line)
                if line.startswith(b"endmodule"):
                    active=False
    check(data and not active,"missing or truncated PDS ROM")
    body=b"".join(data)
    check(b"$readmem" not in body and b"gop" not in body,"RTL or physical placeholder")
    types=Counter(re.findall(r"\bGTP_(\w+)\b",body.decode("utf8",errors="ignore")))
    check(any(t.startswith(("DRM","RAM","LUT")) for t in types),"no memory content")
    return body,dict(types)


def perform(args,work,log):
    with (work/log).open("xb") as f:
        p=subprocess.run(args,cwd=work,env=IVL,timeout=240,stdout=f,stderr=subprocess.STDOUT,
                         creationflags=subprocess.CREATE_NO_WINDOW|subprocess.BELOW_NORMAL_PRIORITY_CLASS)
        check(p.returncode==0,f"primitive readback interrupted. Inspect {work.name}/{log}")


def decode(stream,expected):
    check(len(stream)==30108,"ROM length")
    k=0
    chunks=[]
    for number in range(30):
        magic,typ,epoch,ordinal,n=unpack_from("<HBBHH",stream,k)
        check((magic,typ,epoch,ordinal,n)==(0x55aa,16,1,number,min(1024,29808-1024*number)),
              f"header mismatch at packet {number}")
        end=k+8+n
        check(crc_hqx(stream[k:end],65535)==unpack_from("<H",stream,end)[0],
              f"bad CRC16 at packet {number}")
        chunks.append(stream[k+8:end])
        k=end+2
    grid=b"".join(chunks)
    check(k==len(stream) and len(grid)==29808 and crc32(grid)==expected,"grid CRC32 or length")
    return digest(grid)


def readback(name,label):
    src,m=inspect_lab(name)
    vm=src/"prj_tasks/syn_1/synthesize"/(TOP+"_syn.vm")
    check(vm.resolve()==vm,"aliased netlist")
    body,types=extract(vm)
    check(re.fullmatch(r"[a-z][a-z0-9_]{0,20}",label),"label")
    work=OUT/(name+"_rom_"+label)
    check(work.resolve()==work and not work.exists(),"fresh readback directory required")
    work.mkdir()
    put(work/"rom.vm",body)
    print("Synthetic ROM instances",types,flush=True)
    args=[OSS/"bin/iverilog.exe","-g2012","-s","GRS_INST","-s","tb_syn_rom",
          "-o","probe.vvp","-y",MODELS,HERE/"grs.sv",HERE/"tb_syn_rom.sv","rom.vm"]
    perform(args,work,"compile.log")
    perform([OSS/"bin/vvp.exe","probe.vvp"],work,"run.log")
    got=(work/"contents.bin").read_bytes()
    expected=bytes.fromhex((src/"src/nodes.mem").read_text(encoding="ascii"))
    if got!=expected:
        bad=next((i for i,(a,b) in enumerate(zip(got,expected)) if a!=b),min(len(got),len(expected)))
        raise AssertionError(f"first synthesized ROM mismatch at offset {bad}")
    grid=decode(got,m["settings"]["GRID_CRC"])
    report=dict(synthetic=True,physical=False,stage=name,bytes=len(got),grid_sha256=grid,
                primitives=types,rom_sha256=digest(got),module_sha256=digest(body),
                netlist_sha256=hashfile(vm),bench_sha256=hashfile(HERE/"tb_syn_rom.sv"),
                models={k:hashfile(MODELS/("GTP_"+k+".v")) for k in types})
    put(work/"result.json",(json.dumps(report,sort_keys=True,indent=2)+"\n").encode("ascii"))
    print("PASS synthesized 30108 bytes, 30 CRC16, node CRC32. No hardware readback.")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("--label",default="check")
    a=p.parse_args()
    readback(a.name,a.label)
