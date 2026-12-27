"""Tiny isolated bit/latency test. No board build, no full-frame replay."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import psutil

from reference import HERE,ROOT,EXTRA,ROM,ZNCC,np,curve,r2,sideband,require,replay

H,W=17,112
TB=HERE/"tb_surface_check.sv"
OWNER=EXTRA.with_name("median_owner_v20.v")
EARLY=HERE/"tb_median_owner.sv"
SUITE=Path(os.environ.get("OSS_CAD_SUITE","D:/cerc01/oss-cad-suite"))/"bin"
SAMPLES_MIB=[]


def tool(name):
    executable=shutil.which(name,path=str(SUITE)) or shutil.which(name)
    require(executable,"missing "+name)
    return str(Path(executable).resolve())


def call(folder,args):
    environment=dict(os.environ,TMP=str(folder),TEMP=str(folder),TMPDIR=str(folder))
    environment["PATH"]=os.pathsep.join((str(SUITE),str(SUITE.parent/"lib"),environment.get("PATH","")))
    parent=psutil.Process()
    with subprocess.Popen(args,cwd=folder,env=environment,stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT,
                          creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0)) as p:
        for _ in range(300):
            rss=parent.memory_info().rss
            children=parent.children(recursive=True)
            for child in children:
                try:
                    rss+=child.memory_info().rss
                except psutil.NoSuchProcess:
                    pass
            SAMPLES_MIB.append(round(rss/1048576.,2))
            if SAMPLES_MIB[-1]>=145:
                break
            try:
                out,_=p.communicate(timeout=.05)
            except subprocess.TimeoutExpired:
                continue
            if p.returncode:
                raise RuntimeError((args[0],p.returncode,out[-1600:].decode("utf8","replace")))
            return out.decode("utf8","replace")
        children=parent.children(recursive=True)
        for child in reversed(children):
            try:
                if child.pid==p.pid or any(a.pid==p.pid for a in child.parents()):
                    child.terminate()
            except psutil.NoSuchProcess:
                pass
        raise RuntimeError("isolated test exceeded time or memory")


def fixture():
    rng=np.random.default_rng(27839)
    left=rng.integers(0,256,(H,W),dtype="u1")
    left[:,55:73]=np.where(np.arange(H)[:,None]%2,255,0)
    y,x=np.indices(left.shape)
    shift=np.where(x<24,8,np.where(x<43,10,np.where(x<67,8,np.where(y<8,7,9))))
    right=left[y,(x+shift)%W]
    med=8*64+rng.integers(-32,32,size=(H,W))
    # Include edges of the D96 support as well as explicit invalid codes.
    med[:,91:100]=np.array([0,63,3*64,4*64,65535,8*64+32,14*64,7*64,10*64])
    med[:,100:106]=np.array([92*64,93*64,94*64,95*64,95*64+32,65535])
    conf=np.full(left.shape,0x2f,"u1")
    conf[:,::13]=0x31
    vl=np.ones(left.shape,dtype=bool)
    vr=vl.copy()
    vl[0,20]=False
    vr[16,50]=False
    return vl,vr,left,right,med,conf


def simulate(folder,inputs):
    packed=np.zeros((H,W),dtype="u8")
    for n,a in zip((1,1,8,8,16,8),inputs,strict=True):
        packed=(packed<<n)|a.astype("u8")
    (folder/"stim.hex").write_text("".join(f"{v:011x}\n" for v in packed.flat),encoding="ascii")
    call(folder,[tool("iverilog"),"-g2012","-s","tb_surface_check",
                 "-o","small.vvp",str(ROM),str(ZNCC),str(EXTRA),str(TB)])
    log=call(folder,[tool("vvp"),"small.vvp"]).splitlines()
    require("PASS "+str(W*H) in log,"missing valid alignment")
    fields=np.array([[int(v) for v in s.split()[1:]] for s in log if s.startswith("S ")])
    require(fields.shape==(H*W,12),"output count")
    return fields.reshape(H,W,12)


def expected(inputs):
    vl,vr,left,right,q,conf=inputs
    y,x=np.indices(q.shape)
    d=(q+32)>>6
    border=((y<5)|(y>=H-5)|(x<6)|(x>=W-6)|
            ((q!=65535)&((d==0)|(x<=d+5))))
    avail=~border&(q!=65535)&(d<96)
    iy,ix=np.nonzero(avail)
    valid=r2(vl,vr,iy,ix,d[iy,ix])
    avail[iy,ix]=valid[0].all((1,2))&valid[1].all((1,2))
    iy,ix=np.nonzero(avail)
    sampled=r2(left,right,iy,ix,d[iy,ix])
    meta=curve(*sampled)
    check=sideband(*sampled)
    full=conf.copy()&63
    full[avail] |= (meta["tex"].astype("u1")<<6)|(meta["refined"].astype("u1")<<7)
    final=q.copy()
    final[avail]=np.where(meta["refined"],64*d[avail]+meta["offset"],q[avail])
    extra=avail & (q>0)&(q<6144)&(d>=4)&(d<=92)&((conf&18)==2)
    def cover(name):
        a=np.zeros_like(q)
        a[avail]=check[name]
        return np.where(extra,a,0)
    return np.stack((y*W+x,left,right,final,full,d&255,q,extra,cover("local"),
                     cover("remote"),cover("risk"),border),axis=2)


def micro(folder):
    inputs=fixture()
    observed=simulate(folder,inputs)
    truth=expected(inputs)
    if not np.array_equal(observed,truth):
        loc=np.argwhere(observed!=truth)
        i,j,k=loc[0]
        raise RuntimeError((len(loc),int(i),int(j),int(k),observed[i,j].tolist(),truth[i,j].tolist()))
    valid=observed[:,:,7].astype(bool)
    risk=observed[:,:,10].astype("u1")[valid]
    alerts=[int(np.count_nonzero(risk&(1<<i))) for i in range(4)]
    require(all(alerts),"fixture does not hit all warning bits")
    y,x=np.nonzero(valid)
    frames=replay(inputs[2],inputs[3],y,x,observed[y,x,3],observed[y,x,4],still=True)
    complete=frames["assessed"]
    require(np.all(frames["possible"]) and complete.any(),"integer mirror")
    for name,col in (("d",5),("local",8),("remote",9),("risk",10)):
        require(np.array_equal(frames[name][complete],observed[y,x,col][complete]),name+" mismatch")
    return dict(raster=[W,H],output_tokens=len(valid.ravel()),bubble_and_flush=True,
                verilog_refined=int(np.count_nonzero(observed[:,:,4]&128)),
                covered_pixels=int(valid.sum()),assessed_after_inversion=int(complete.sum()),
                asserted_risk_bits_LSB_first=alerts,disagreements=0)


def owner(folder):
    call(folder,[tool("iverilog"),"-g2012","-s","tb_median_owner",
                 "-o","owner.vvp",str(OWNER),str(EARLY)])
    response=call(folder,[tool("vvp"),"owner.vvp"])
    summary=next(s for s in response.splitlines() if s.startswith("OWNER "))
    n,over=map(int,summary.split()[1:])
    return dict(tokens=n,over_one_pixel=over,disagreements=0)


def logic(folder,module):
    # Standalone technology-neutral estimate. No constraint files or device placement.
    shutil.copyfile(module,folder/"probe.v")
    script=(f"read_verilog probe.v; synth -top {module.stem} -noabc; "
            "abc -lut 5; clean; write_json proxy.json")
    call(folder,[tool("yosys"),"-Q","-p",script])
    graph=json.loads((folder/"proxy.json").read_text(encoding="utf8"))
    cells=graph["modules"][module.stem]["cells"].values()
    histogram=dict(Counter(c["type"] for c in cells))
    require(not any(k.startswith(("$mul","$mem")) for k in histogram),"unexpected heavy operators")
    return dict(mapped_generic_LUT5=histogram.get("$lut",0),
                flip_flops=sum(v for k,v in histogram.items() if "DFF" in k),cells=histogram,
                technology="ABC generic LUT5 only",pds=False)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--logic",action="store_true")
    parser.add_argument("--record",action="store_true")
    args=parser.parse_args()
    with TemporaryDirectory(dir=HERE) as path:
        folder=Path(path)
        result=micro(folder)
        result["owner"]=owner(folder)
        if args.logic:
            result["proxy"]=logic(folder,EXTRA)
            result["owner"]["proxy"]=logic(folder,OWNER)
    result["sha256"]={f.relative_to(ROOT).as_posix():sha256(f.read_bytes()).hexdigest()
                      for f in (Path(__file__).resolve(),TB,EXTRA,OWNER,EARLY,ROM,ZNCC,HERE/"reference.py")}
    result["sampled_peak_mib"]=max(SAMPLES_MIB)
    if args.record:
        (HERE/"micro.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    result.pop("sha256")
    print(result)


if __name__=="__main__":
    main()
