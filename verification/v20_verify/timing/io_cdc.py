"""Audit both input sampling stages and their real consumer ports after ADS."""
from argparse import ArgumentParser
import re

from io_audit import inspect,board_cdc,check,TOP,report,scoped_reader,save


class SampledChains(board_cdc.Check):
    # The two old direct IBUF input names became module-local ports once
    # the two-stage sampler was inserted. Verify the full hierarchy below
    # before checking those exact ports against the original CDC checks.
    def chain(self,stem,source,clk,reset,pin="R"):
        names={"nt_cam1_href":"href_left_async","nt_cam2_href":"href_right_async",
               "nt_cam1_vsync":"vsync1","nt_cam2_vsync":"vsync2"}
        super().chain(stem,names.get(source,source),clk,reset,pin)


def route(mods,parent,cell,kind,wanted):
    found=re.findall(r"^    ("+kind+r"(?:_\w+)?)\s+"+cell+r" \(([^;]+);",mods[parent],re.M)
    check(len(found)==1 and found[0][0] in mods,"missing instance "+parent+"/"+cell)
    child,raw=found[0]
    pairs=re.findall(r"\.(\w+)\s+\(([^)]+)\)",raw)
    ports=dict(pairs)
    check(len(ports)==len(pairs) and all(ports.get(k)==v for k,v in wanted.items()),
          "incorrect port "+parent+"/"+cell)
    return child


def verify_inputs(mods):
    top=mods[TOP]
    for eye,name,side,slot in ((1,"a","left","first"),(2,"b","right","second")):
        pins=[f"data[{bit}]" for bit in range(8)]+["href","vsync"]
        pin=lambda k:f"nt_cam{eye}_{k}"
        out=lambda k:f"sample{eye}_{k}"
        linked={pin(k):pin(k) for k in ("vsync","href","data","pclk")}
        linked["aligned"]="{"+", ".join(out(k) for k in pins[::-1])+"}"
        sampler=route(mods,TOP,f"camera{eye}_io","osh4_dvp_io_v20",linked)
        text=mods[sampler]
        check(text.count("GTP_DFF")==20 and text.count('PAP_IO_REGISTER="TRUE"')==10 and
              text.count('PAP_PRESERVE="TRUE"')==10,"input register inventory")
        for bit,k in enumerate(pins):
            port=f"cam{eye}_{k}"
            ibuf=[raw for raw in re.findall(r"GTP_INBUF [^;]+;",top) if f".I ({port})" in raw]
            check(len(ibuf)==1 and f".O ({pin(k)})" in ibuf[0],"missing direct IBUF "+port)
            for source,capture,tag,key in ((pin(k),f"pad_q[{bit}]","IO_REGISTER","pad_q"),
                                           (f"pad_q[{bit}]",f"aligned[{bit}]","PRESERVE","hub_q")):
                marker='(* PAP_'+tag+'="TRUE" *)'
                pat=re.escape(marker)+r"\s+GTP_DFF [^;]+?\\?"+key+r"\["+str(bit)+r"\]\s+\(([^;]+);"
                cells=re.findall(pat,text)
                check(len(cells)==1 and dict(re.findall(r"\.(\w+)\s+\(([^)]+)\)",cells[0]))==
                      dict(CLK=pin("pclk"),D=source,Q=capture),"register chain "+port)
            check(text.count(f"(pad_q[{bit}])")==2,"unbuffered tap "+port)
        for raw in ("href","vsync","data"):
            check(top.count("("+pin(raw)+")")==(1 if raw=="data" else 2),"raw pin bypass")
        clk=pin("pclk")
        control={"vs_"+name:out("vsync"),"href_"+name:out("href"),clk:clk}
        sens=route(mods,TOP,"sensors","hd_sensor_v20",control)
        pipe=route(mods,TOP,"pipeline","osh4_pipeline_v20",{**control,name:out("data")})
        eyes=route(mods,pipe,"eyes","hd_ingress_v20",{k:k for k in (*control,name)})
        row=route(mods,eyes,slot,"hd_dvp_rows_v20",dict(data=name,href="href_"+name,
                                                      vsync="vs_"+name,**{clk:clk}))
        fmt=route(mods,sens,"monitor_"+name,"hd_sensor_format_v20",
                  dict(href="href_"+name,vs="vs_"+name,**{clk:clk}))
        route(mods,sens,"init","hd_init_v20",{"vsync"+str(eye):"vs_"+name})
        for mod,inst in ((eyes,"stamp"),(sens,"stamps")):
            route(mods,mod,inst,"pair_timestamp_v6",{"href_"+side+"_async":"href_"+name,
                  f"cam{eye}_vs_tog_async":"t"+name})
        for module,fields in ((row,{"hv":"href","fv":"vsync"}),(fmt,{"prev_h":"href","prev_vs":"vs"})):
            for saved,src in fields.items():
                found=re.findall(r"\\?\b"+saved+r"(?:_vname)?\s+\(\s*\.Q[^;]+;",mods[module])
                check(len(found)==1 and ".CLK ("+clk+")" in found[0]
                      and ".D ("+src+")" in found[0],"row or format input "+saved)


def small_modules(vm):
    modules={}
    prefixes=(b"module osh4_dvp_",b"module osh4_pg200_",b"module hd_dvp_rows_",
              b"module hd_sensor_format_",b"module hd_sensor_v",b"module hd_init_v",
              b"module pair_timestamp_",b"module osh4_pipeline_",b"module hd_ingress_")
    with vm.open("rb") as src:
        for line in src:
            if line.startswith(prefixes):
                name=line.decode().split()[1]
                parts=[]
                for row in src:
                    if row.startswith(b"endmodule"):
                        break
                    parts.append(row)
                check(name not in modules and parts,"duplicate or empty module")
                modules[name]=b"".join(parts).decode("utf8",errors="replace")
    return modules


def audit(name):
    d,_=inspect(name)
    path=d/"prj_tasks/syn_1/synthesize"/(TOP+"_syn.vm")
    check(path.resolve(strict=True)==path,"indirect netlist")
    verify_inputs(small_modules(path))
    with scoped_reader(board_cdc,select=inspect,Check=SampledChains):
        result=board_cdc.audit(name,True)
    check(result["net_sha256"]==report.hashfile(path),"netlist changed")
    result.update(input_registers=20,distribution_registers=20)
    save(d/"cdc.json",result)
    print("PASS 20 IBUF, 20 PAD DFF, 20 local DFF, both formatters and both timestamp paths")
    print("Gray pointer bits",result["gray_sources"],"stages",result["gray_sync"])


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("name")
    audit(p.parse_args().name)
