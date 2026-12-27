"""Replay independent 720p DVP pins through the exact staged dual row stores."""
from argparse import ArgumentParser
import json
import re
import subprocess
from io_stage import HERE,OUT,PADS,verify,check,inspect,put,digest


MODULES=(PADS,"hd_sensor_v20.v","hd_dvp_rows_v20.v","hd_ingress_v20.v","pair_timestamp_v6.v")


def attestation(name,label):
    _,rec=inspect(name)
    check(re.fullmatch("[a-z][a-z0-9_]{0,15}",label),"test label")
    work=OUT/(name+"_dual_"+label)
    check(work.resolve()==work,"indirect pair evidence")
    log=(work/"run.log").read_bytes()
    expected=[]
    for direction in (1,-1):
        for f in range(1,4):
            expected.append(f"separation={direction*2250} f={f} count={920320 if f==2 else 921600} "
                            f"dt={-direction*(644 if f==2 else 643)} commit={int(f!=2)}")
    expected.append("PASS RGB565 full=4 truncated=2 exact_pixels=5527040 offsets=+2250,-2250")
    check(log.decode("ascii").replace("\r","").splitlines()==expected,"dual-eye evidence mismatch")
    return dict(stage=name,synthetic=True,physical=False,recipe=rec["recipe_sha256"],
                files={m:rec["sources"][m] for m in MODULES},output=digest(log),
                benches={x:digest((HERE/x).read_bytes()) for x in ("pad_pair.cpp","pad_pair.sv")})


def review(name,label):
    expected=attestation(name,label)
    target=OUT/(name+"_dual_"+label)/"result.json"
    check(target.resolve()==target and json.loads(target.read_bytes())==expected,"foreign pair test")
    print("PASS original 5527040 pixel pairs and ordered result log.")


def verify_pair(name,label):
    dest,_=inspect(name)
    check(re.fullmatch("[a-z][a-z0-9_]{0,15}",label),"test label")
    work=OUT/(name+"_dual_"+label)
    check(work.resolve()==work and not work.exists(),"use a fresh simulation label")
    work.mkdir()
    obj=work/"obj"
    obj.mkdir()
    env=dict(verify.ENV,TEMP=str(work),TMP=str(work),TMPDIR=str(work))
    def cmd(args,log):
        with (work/log).open("xb") as f:
            subprocess.run(args,cwd=work,env=env,check=True,timeout=180,stdout=f,
                           stderr=subprocess.STDOUT,
                           creationflags=subprocess.CREATE_NO_WINDOW|subprocess.BELOW_NORMAL_PRIORITY_CLASS)
    waiver=work/"board.vlt"
    put(waiver,b'`verilator_config\n'
        b'lint_off -rule PINMISSING -file "*hd_ingress_v20.v"\n'
        b'lint_off -rule PINMISSING -file "*hd_sensor_v20.v"\n'
        b'lint_off -rule WIDTHTRUNC -file "*pair_timestamp_v6.v"\n'
        b'lint_off -rule WIDTHEXPAND -file "*pair_timestamp_v6.v"\n')
    cpp=HERE/"pad_pair.cpp"
    top=HERE/"pad_pair.sv"
    cmd([verify.OSS/"bin/verilator_bin.exe","--cc","--Mdir",obj.as_posix(),"--top-module","pad_pair",
         "-Wall","-Wno-PINCONNECTEMPTY","-Wno-UNUSEDPARAM","-Wno-UNUSEDSIGNAL","-Wno-SYNCASYNCNET",
         "-Wno-DECLFILENAME",waiver.as_posix(),top.as_posix(),
         *((dest/"src"/m).as_posix() for m in MODULES)],"lint.log")
    inc=verify.INC
    exe=work/"pair.exe"
    cmd([verify.GCC/"g++.exe","-std=c++17","-Wno-attributes","-O2","-DVL_TIME_CONTEXT",
         "-I"+obj.as_posix(),"-I"+inc.as_posix(),"-I"+(inc/"vltstd").as_posix(),
         inc/"verilated.cpp",inc/"verilated_threads.cpp",*sorted(obj.glob("*.cpp")),
         cpp,"-lpsapi","-o",exe],"compile.log")
    cmd([exe],"run.log")
    summary=attestation(name,label)
    put(work/"result.json",(json.dumps(summary,indent=2)+"\n").encode("ascii"))
    print((work/"run.log").read_text(encoding="ascii"))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("label")
    p.add_argument("--review",action="store_true")
    a=p.parse_args()
    (review if a.review else verify_pair)(a.name,a.label)
