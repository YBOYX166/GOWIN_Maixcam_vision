"""Poison the same-address reads highlighted by PDS and compare observable data.

Simulation-only. The diagnostic muxes are never part of synthesis. For memories
with unrelated clocks, the write level is sampled at the read edge. This is a
conservative digital experiment and is not an analogue CDC or MTBF proof.
"""
from argparse import ArgumentParser
import json
import re

import depth
from compare_lab import same_inputs
from command import request
from packed import specialize
from report import hashfile
from stage import put, check, digest
from verify import HERE, OUT, OSS, INC, IVL
import grid


def ports():
    groups={}
    def add(mod,ram,read,write,enable):
        groups.setdefault(mod,{})[ram]=(read,write,enable)
    add("grid_commit_v9","stage","read_index","byte_address[AW+2:3]","write_word")
    add("udp_packet_framer","rx_lut_buf","lut_com_idx","pay_off[10:0]",
        "rst_n && udp_rx_valid && !udp_rx_sop && rx_in_pkt && rx_idx>=8 && rx_is_pay && "
        "rx_msg_type==8'h10 && rx_magic_r==16'h55aa && pay_off<1536")
    add("hd_depth_path_v20","memory","ahead","put[RAW_AW-1:0]","fire && used<(1<<RAW_AW)")
    add("rect_join_v6","fifo_ram","rd_ptr[FIFO_AW-1:0]","wr_ptr[FIFO_AW-1:0]","do_wr")
    add("fwd_line_swap_v5","line_ram","rd_addr","wr_pend_addr","wr_pend_v")
    add("osh4_record_bank_v20","memory","ra","wa","we")
    for k in ("00","01","10","11"):
        add("grid_lut_interp","lut_b"+k,"ra"+k,"w_addr",
            "lut_wr_en && w_addr<BANK_D && w_bank==2'b"+k)
        add("remap_bilinear","bank"+k,"raddr_"+k,"wr_addr",
            "rst_n && in_valid && wr_addr<BANK_DEPTH && wr_bank==2'b"+k)
    for k in ("lb_l","lb_r"):
        add("ad_census7_omni",k,"rd_x_eff","a1_x","rst_n && a1_step")
    for k in ("lb_l","lb_r","q_lb","conf_lb"):
        add("zncc11_refine_v6",k,"rd_x_eff","a1_x","rst_n && !flush && a1_step")
    for k,idx in (("ul_row","x_eff"),("u_row","x_eff"),("ur_row","x_p1"),
                  ("prev_luma_u","x_eff"),("prev_luma_ur","x_p1")):
        add("sgm_5path_wta_fused",k,idx,"w1_x","rst_n && w1_v")
    add("sgm_5path_wta_fused","r_disp_buf","r_rd_a1","r_wr_addr","rst_n && b2_v")
    add("sgm_5path_wta_fused","l_rec_buf","l_rd_addr","b3d_wr_addr","rst_n && b3d_v")
    add("sgm_5path_wta_fused","mlb_pack","mwr_x_eff","m1_x","rst_n && m1_step")
    add("ccl_3d_locator","row_lbl","x_eff","row_waddr","row_we")
    add("ccl_3d_locator","run_fifo","rf_rd_ptr[RUN_FIFO_AW-1:0]","rf_waddr","rf_we")
    add("ccl_3d_locator","eq_fifo","ef_rd_ptr[EQ_FIFO_AW-1:0]","ef_waddr","ef_we")
    add("ccl_3d_locator","stats_ram","st_raddr_mux","st_waddr","st_we")
    add("ccl_3d_locator","eq_parent","eq_raddr","eq_waddr","eq_we")
    add("hd_dvp_rows_v20","pixels","{src,column}","{dst,x}",
        "!reset && seen && !poison && !full && !vsync && href && take && x<W && y<H")
    add("hd_dvp_rows_v20","labels","src","dst","push")
    add("osh4_stream_v20","payload","{rslot,rd}","{wslot,chunk}","write_ok")
    add("osh4_stream_v20","tags","{rslot,rd_tag}","{wslot,slice}",
        "write_ok && chunk[7:4]==1 && slice<12")
    add("osh4_ddr_bridge_v20","cache","waiting ? read_offset : ra[8:5]","beat","take_r")
    add("osh4_ddr_bridge_v20","commands","{rp[2:0],(start ? 4'd0 : next_beat)}",
        "{wp[2:0],offset}","give || miss")
    return groups


def observer(module,src,signals):
    text=src.decode("latin1")
    head=""
    tail=""
    for ram,(read,write,enable) in signals.items():
        # Replace only the RHS and local simulation counters, retaining
        # every original enclosing clock, reset and guard statement.
        pos="memory_test_"+ram
        expr=ram+"["+read+"]"
        target=r"(\b\w+)\s*<=\s*"+re.escape(expr)+r"\s*;"
        found=re.findall(target,text)
        check(len(found)==1,module+" ambiguous read of "+expr)
        addr=re.findall(re.escape(ram+"["+write+"]")+r"\s*<=",text)
        check(len(addr)==1,module+" missing write to "+ram)
        dest=found[0]
        hit=f"(({enable}) && (({read})==({write})))"
        flag=pos+"_collision"
        text=re.sub(target,lambda _:f"""begin
          {dest} <= ({pos}_invert && {flag}) ? ~{expr} : {expr};
          {pos}_reads <= {pos}_reads+1;
          if({flag}) {pos}_hits <= {pos}_hits+1;
        end""",text)
        head+=f"""
    integer {pos}_hits=0, {pos}_reads=0;
    wire {flag};
    bit {pos}_invert;
    initial {pos}_invert=$test$plusargs("invert");
"""
        tail+=f"""
    assign {flag}={hit};
    final $display("RAM %m/{ram} %0d %0d %0d",{pos}_reads,{pos}_hits,{pos}_invert);
"""
    if module=="ccl_3d_locator":
        tail+="""
    always @(posedge clk)if(rst_n && out_valid)
        $display("LOC %h",{out_found,out_x0,out_y0,out_x1,out_y1,out_area,
            out_x_mm,out_y_mm,out_z_mm,out_obj_valid,out_obj_x0,out_obj_y0,
            out_obj_x1,out_obj_y1,out_obj_area,out_obj_x_mm,out_obj_y_mm,
            out_obj_z_mm,out_lbl_overflow,out_frame_invalid,out_err_flags,out_fg_pix_cnt});
"""
    begin=re.search(r"^module\s+"+module+r"\b",text,re.M)
    check(begin,"module name")
    finish=re.search(r"^[ \t]*\);",text[begin.end():],re.M)
    check(finish,"port declaration for "+module)
    start=begin.end()+finish.end()
    end=text.index("endmodule",start)
    return (text[:start]+head+text[start:end]+tail+text[end:]).encode("latin1")


def prepared(before,after):
    _,lab,_=same_inputs(before,after)
    files=specialize(depth.files())
    for key,v in files.items():
        if key not in ("osh4_grid_rom_v20.v",depth.MODEL+".sv"):
            check((lab/"src"/key).read_bytes()==v,"lab/fixture source mismatch: "+key)
    pristine={k:digest(v) for k,v in files.items()}
    for m,records in ports().items():
        files[m+".v"]=observer(m,files[m+".v"],records)
    return files,pristine


def build(home,files,pristine,lint):
    src=home/"src";obj=home/"obj"
    src.mkdir()
    obj.mkdir()
    for k,v in files.items():
        put(src/k,v)
    seal=dict(original=pristine,observed={k:digest(v) for k,v in files.items()})
    put(home/"inputs.json",json.dumps(seal,sort_keys=True,indent=2).encode())
    run=depth.execute
    run([OSS/"bin/iverilog.exe","-g2012","-tnull","-s",depth.MODEL,*sorted(files)],src,home/"iv.log",IVL)
    flags=["-Wno-"+key for key in ("WIDTH CASEINCOMPLETE UNSIGNED CMPCONST UNUSED "
           "UNOPTFLAT DECLFILENAME BLKSEQ LATCH PINMISSING").split()]
    run([OSS/"bin/verilator_bin.exe","--cc","--Mdir",obj.as_posix(),"--top-module",depth.MODEL,
         *flags,*sorted(files)],src,home/"verilate.log")
    if lint:
        print("PASS collision monitors elaborate. No stimulus.")
        return
    bodies=[INC/"verilated.cpp",INC/"verilated_threads.cpp",*sorted(obj.glob("*.cpp"))]
    driver=(HERE/depth.DRIVER).read_bytes()
    check(driver.count(b"int main(){")==1,"driver changed")
    driver=driver.replace(b"int main(){",b"int main(int argc,char**argv){Verilated::commandArgs(argc,argv);")
    put(obj/depth.DRIVER,driver)
    put(obj/"combo.cpp",(HERE/"combo.cpp").read_bytes())
    put(obj/"compile.rsp","".join(f'"{p.as_posix()}"\n' for p in bodies).encode())
    exe=home/"watch.exe"
    run([*depth.compiler(obj),depth.DRIVER,"@compile.rsp","-lpsapi","-o",exe],obj,home/"build.log")
    put(home/"model.sha256",hashfile(exe).encode())
    print("PASS built",len(bodies),"units",flush=True)


def trace(home,flip):
    t=home/("inverted" if flip else "control")
    t.mkdir()
    put(t/"nodes.mem",grid.image(grid.stream(grid.fixture(),1)))
    put(t/"commands.bin",request(0xda123456,"live")+request(0xda123456,"history"))
    exe=home/"watch.exe"
    check(exe.resolve()==exe and hashfile(exe)==(home/"model.sha256").read_text(),"model changed")
    depth.execute([exe]+(["+invert"] if flip else []),t,t/"simulation.log")
    text=(t/"simulation.log").read_text(encoding="ascii")
    check("PASS clocks=" in text,"simulation incomplete")
    entries={}
    for key,reads,hits,mode in re.findall(r"^RAM (\S+) (\d+) (\d+) (\d+)",text,re.M):
        check(key not in entries and int(mode)==int(flip),"duplicate or inactive observer")
        entries[key]=[int(reads),int(hits)]
    check(len(entries)==51,f"expected 51 monitored arrays, got {len(entries)}")
    loc=re.findall(r"^LOC ([0-9a-fA-F]+)",text,re.M)
    files={k:hashfile(t/k) for k in ("wire.bin","receipts.bin")}
    info=dict(arrays=entries,locations=loc,hashes=files)
    put(t/"observations.json",json.dumps(info,sort_keys=True,indent=2).encode())
    print(t.name,len(entries),"arrays",len(loc),"CCL completions",flush=True)
    return info


def compare(home,lab,ref):
    def data(run):
        return json.loads((home/run/"observations.json").read_bytes())
    a,b=data("control"),data("inverted")
    check(a==b,"flipped same-address reads changed externally visible results or activity")
    check(a["locations"],"CCL not exercised")
    for file,h in a["hashes"].items():
        check(hashfile(ref/file)==h,"baseline comparison: "+file)
    for name in ("control","inverted"):
        depth.compare(home/name)
    flags={k:v for k,v in a["arrays"].items() if v[1]}
    used=sum(v[0]>0 for v in a["arrays"].values())
    result=dict(wire=a["hashes"]["wire.bin"],same_output=True,monitors=51,
                nonzero_reads=used,physical=False,mtbf=None,
                ccl_completions=len(a["locations"]),same_address=flags,
                scope="synthetic five-frame digital test and one short right row")
    if (lab/"audit.json").is_file():
        report=json.loads((lab/"audit.json").read_bytes())
        seen=set()
        for name in a["arrays"]:
            path=name.split(".stream.",1)[1].replace(".","/")
            seen.add(path)
        alarms={k.replace(".","/") for k in report["physical_review"]["ram_collision_review"]}
        expected={p[len("pipeline/"):] for p in alarms if p.startswith("pipeline/")}
        check(seen==expected,f"monitor path mismatch {sorted(expected^seen)[:4]}")
        result["route_matched"]=len(seen)
    path=home/("routed_result.json" if "route_matched" in result else "result.json")
    body=(json.dumps(result,sort_keys=True,indent=2)+"\n").encode()
    if path.exists():
        check(path.read_bytes()==body,"collision result drift")
    else:
        put(path,body)
    print("PASS monitors",len(a["arrays"]),"overlap observed on",len(flags),
          "CCL",len(a["locations"]),"matched paths",result.get("route_matched","pending route"))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("before")
    p.add_argument("after")
    p.add_argument("name")
    p.add_argument("--reference",default="depth_trial")
    p.add_argument("--step",choices=("lint","build","run","audit","all"),default="all")
    args=p.parse_args()
    for name in (args.name,args.reference):
        check(re.fullmatch(r"[a-z][a-z0-9_]{1,30}",name) and (OUT/name).resolve()==OUT/name,"path")
    home=OUT/args.name
    files,pristine=prepared(args.before,args.after)
    if args.step in ("all","build","lint"):
        home.mkdir()
        build(home,files,pristine,args.step=="lint")
    if args.step in ("all","run"):
        record=json.loads((home/"inputs.json").read_bytes())
        check(pristine==record["original"] and
              {k:digest(v) for k,v in files.items()}==record["observed"],"fixture changed")
        trace(home,False)
        trace(home,True)
    if args.step in ("all","run","audit"):
        compare(home,OUT/args.after,OUT/args.reference)
