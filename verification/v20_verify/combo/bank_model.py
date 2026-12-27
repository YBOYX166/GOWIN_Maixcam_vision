"""Exercise the FIFO RAM modes used by two isolated PG200 synthesis runs.

Read the parameter lists of the mapped RAMs. Connect known test ports to
those primitives and compare the two storage cadences. This is not an SDF
simulation and does not test arbitrary PDS-optimized control logic.
"""
from argparse import ArgumentParser
import json
import re

from compare_lab import same_inputs
from packed import BANK
from report import hashfile
from rom_audit import perform
from stage import MODELS, TOP, put, check, digest
from verify import OUT, HERE, OSS


def instance_configs(project,packed):
    net=project/"prj_tasks/syn_1/synthesize"/(TOP+"_syn.vm")
    check(net.resolve(strict=True)==net,"unknown netlist path")
    module="osh4_record_bank_v20" if packed else "osh4_history_v20"
    label="memory" if packed else "fifo"
    active=False
    lines=[]
    with net.open(encoding="utf8",errors="replace") as f:
        for line in f:
            if line.startswith("module "+module) and line.split()[1]==module:
                check(not lines,"duplicate FIFO owner")
                active=True
            if active:
                lines.append(line)
                if line.startswith("endmodule"):
                    active=False
    check(lines and not active,"netlist lacks complete "+module)
    body="".join(lines)
    pattern=(r"GTP_DRM36K_E1\s+/\* ("+label+r"_\d+) \*/\s+#\((.*?)\)\s+\1\s+\((.*?)\);")
    matches=re.findall(pattern,body,re.S)
    check(len(matches)==(2 if packed else 4),"mapped FIFO count")
    configs=[]
    for key,params,pins in sorted(matches):
        conf=dict(re.findall(r"\.(\w+)\(([^)\s]+)\)",params))
        width_parameter=conf.get("DATA_WIDTH_A")
        check(width_parameter in {"64","72"},"unsupported width")
        expected={"RAM_MODE":'"SIMPLE_DUAL_PORT"',"RAM_CASCADE":'"NONE"',
                  "DATA_WIDTH_B":width_parameter,"DOA_REG":"0","DOB_REG":"0",
                  "WRITE_MODE_A":'"NORMAL_WRITE"',"WRITE_MODE_B":'"NORMAL_WRITE"',
                  "ECC_READ_EN":'"FALSE"',"ECC_WRITE_EN":'"FALSE"'}
        check(all(conf.get(k)==v for k,v in expected.items()),"unexpected mapped storage mode")
        indices=[]
        for offset,port in ((0,"A"),(36,"B")):
            addr=re.search(r"\.ADDR"+port+r"\s+\(\{([^}]+)\}\)",pins)
            terms=addr[1].split(", ") if addr else []
            width=9 if packed else 5
            check(len(terms)==16 and terms[-6:]==["1'b1"]*6 and
                  terms[:10-width]==["1'b1"]*(10-width) and
                  all(not t.startswith("1'b") for t in terms[10-width:-6]),
                  "unexpected mapped address")
            check(re.search(r"\.CLK"+port+r"\s+\(clk\)",pins),"wrong storage clock")
            output=re.search(r"\.DO"+port+r"\s+\(\{([^}]+)\}\)",pins)
            signals=output[1].split(", ") if output else []
            check(len(signals)==36,"unhandled mapped data port")
            for bit,name in enumerate(reversed(signals)):
                if "_floating" not in name:
                    check(width_parameter=="72" or bit%9!=8,"non-data bit used")
                    indices.append(offset+bit)
        check(re.search(r"\.WEB\s+\(1'b0\)",pins),"unexpected write port")
        configs.append((params,indices))
    check(sum(len(x[1]) for x in configs)==(128 if packed else 256),"mapped data width")
    return configs,hashfile(net)


def wrapper(params,packed):
    depth=9 if packed else 5
    bits=128 if packed else 256
    name="packed_drm" if packed else "legacy_drm"
    padded=len(params)*72
    code=f"""module {name}(
    input wire clk,we,re,
    input wire [{depth-1}:0] wa,ra,
    input wire [{bits-1}:0] data,
    output wire [{bits-1}:0] q
);
    wire [15:0] aw={{{10-depth}'d{(1<<(10-depth))-1},wa,6'd63}};
    wire [15:0] ar={{{10-depth}'d{(1<<(10-depth))-1},ra,6'd63}};
    wire [{padded-1}:0] din;
    wire [{padded-1}:0] dout;
"""
    # Preserve actual parity holes. The PDS mapper may choose four
    # 9-bit groups or four 8-bit groups per port, even in the same bank.
    index=0
    for i,(p,lanes) in enumerate(params):
        lo=i*72
        for pin in range(72):
            wire=lo+pin
            if pin in lanes:
                code+=f"    assign din[{wire}]=data[{index}]; assign q[{index}]=dout[{wire}];\n"
                index+=1
            else:
                code+=f"    assign din[{wire}]=1'b1;\n"
        code+=f"""
    GTP_DRM36K_E1 #({p}) cell_{i}(
        .DIA(din[{lo}+:36]),.DIB(din[{lo+36}+:36]),
        .DOA(dout[{lo}+:36]),.DOB(dout[{lo+36}+:36]),
        .ADDRA(aw),.ADDRB(ar),.BWEA(8'hff),.BWEB(4'hf),
        .CSA(3'd7),.CSB(3'd7),.ADDRA_HOLD(1'b0),.ADDRB_HOLD(1'b0),
        .CEA(we),.CEB(re),.CLKA(clk),.CLKB(clk),
        .INJECT_DBITERR(1'b1),.INJECT_SBITERR(1'b1),
        .ORCEA(1'b1),.ORCEB(1'b1),.RSTA(1'b0),.RSTB(1'b0),
        .WEA(1'b1),.WEB(1'b0));
"""
    return code+"endmodule\n"


def model(rtl):
    code=rtl.decode("ascii").replace("\r\n","\n")
    code=code.replace("module osh4_record_bank_v20(","module osh4_record_model_v20(")
    start=code.index('    (* syn_ramstyle="block_ram" *)')
    end=code.index("    reg put_odd",start)
    code=code[:start]+code[end:]
    code=code.replace("reg [127:0] upper,returned,lower;","reg [127:0] upper,lower;\n    wire [127:0] returned;")
    start=code.index("    always @(posedge clk)begin\n        if(we)memory[wa]")
    end=code.index("    // First half",start)
    return code[:start]+"""    packed_drm mem(.clk(clk),.we(we),.re(re),
        .wa(wa),.ra(ra),.data(data),.q(returned));
"""+code[end:]


def compare(before,after,name):
    da,db,seal=same_inputs(before,after)
    old,h1=instance_configs(da,False)
    new,h2=instance_configs(db,True)
    check(re.fullmatch(r"[a-z][a-z0-9_]{1,24}",name),"workspace label")
    out=OUT/name
    check(out.resolve()==out and not out.exists(),"fresh output directory")
    out.mkdir()
    bench=HERE/"tb_record_model.sv"
    rtl=db/"src"/BANK
    macros=wrapper(old,False)+wrapper(new,True)+model(rtl.read_bytes())
    put(out/"drms.v",macros.encode("ascii"))
    perform([OSS/"bin/iverilog.exe","-g2012","-s","GRS_INST","-s","tb_record_model",
             "-y",MODELS,"-o","test.vvp",HERE/"grs.sv",bench,rtl,"drms.v"],out,"compile.log")
    perform([OSS/"bin/vvp.exe","test.vvp"],out,"run.log")
    text=(out/"run.log").read_text(encoding="ascii",errors="replace")
    ok="PASS history words=2016 shared=224 adjacent wr/rd=576/512 descriptors=8"
    check(text.count(ok)==1 and not re.search(r"error|collision|warning|violation",text,re.I),
          "unresolved RAM result")
    record=dict(inputs=seal,netlists=[h1,h2],model=hashfile(MODELS/"GTP_DRM36K_E1.v"),
                bench=hashfile(bench),simulation_macros=digest(macros.encode("ascii")),
                physical=False,sdf=False,words=2016,baseline=224)
    put(out/"result.json",(json.dumps(record,sort_keys=True,indent=2)+"\n").encode())
    print(ok)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("before")
    p.add_argument("after")
    p.add_argument("name")
    args=p.parse_args()
    compare(args.before,args.after,args.name)
