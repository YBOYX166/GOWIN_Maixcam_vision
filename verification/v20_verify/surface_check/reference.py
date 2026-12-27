"""Exact integer reference for the v6 3-point ZNCC and an independent R2 sideband.

The local checker never receives a cuboid, predicted disparity, physical size,
target distance, material class, test label, or a candidate chosen by a solver.
It cannot change q, a mask, a threshold or an upstream decision.
"""
import os
from pathlib import Path
import re
for name in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name]="1"
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
CORE=ROOT/"hardware"/"fpga_core"
EXTRA=ROOT/"hardware"/"pds_board_vga64"/"contest_v20"/"surface_check"/"surface_check_v20.v"
ROM=CORE/"log2_q16_v5.v"
ZNCC=CORE/"zncc11_refine_v6.v"
LOW,THRESHOLD,CURVATURE=-566484,-81460,1891


def require(ok,reason):
    if not ok:
        raise ValueError(reason)


def _rom():
    pairs=re.findall(r"8'd(\d+):\s+rom_val\s+=\s+25'h([0-9a-fA-F]+);",ROM.read_text("utf8"))
    require([int(x) for x,_ in pairs]==list(range(256)),"unrecognized lg ROM")
    code=ZNCC.read_text("utf8")
    require(all(s in code for s in ("-24'sd81460","-24'sd566484","25'sd1891")),"unexpected v6")
    return np.array([int(x,16) for _,x in pairs],dtype=np.int32)


LUT=_rom()


def lg(x):
    # frexp returns the exact leading-one index for all <=31-bit operands.
    z=np.maximum(x,1).astype(np.int32)
    exponent=np.frexp(z.astype(float))[1]-1
    norm=z << (30-exponent)
    rom=LUT[(norm>>22)&255]
    delta=(((rom>>16)*((norm>>14)&255)+128)>>8)
    return ((exponent<<16)+(rom&65535)+delta).astype(np.int32)


def moments(left,right):
    """Lane order is [d-1,d,d+1]. A larger disparity samples further left."""
    n=len(left)
    require(left.shape==(n,11,11) and right.shape==(n,11,13),"wrong R2 input")
    l=left.astype(np.int32)
    r=right.astype(np.int32)

    def sigma(a):
        return np.sum(a,axis=(-2,-1),dtype=np.int32)

    sum_l=sigma(l)
    vl=121*sigma(l*l)-sum_l*sum_l
    lg_l=lg(vl)
    result=[]
    for dx in (2,1,0):
        other=r[:,:,dx:dx+11]
        sum_r=sigma(other)
        vr=121*sigma(other*other)-sum_r*sum_r
        cov=121*sigma(l*other)-sum_l*sum_r
        positive=(vl>0)&(vr>0)&(cov>0)
        t=2*lg(cov)-lg_l-lg(vr)
        result.append(np.where(positive,np.maximum(t,LOW),LOW))
    return np.stack(result,axis=1)


def curve(left,right):
    score=moments(left,right)
    less,mid,more=score.T
    tex=mid>=THRESHOLD
    peak=(mid>=less)&(mid>=more)
    den=2*mid-less-more
    refined=tex & peak & (den>CURVATURE)
    offset=np.where(refined,(64*(more-less)+den)//(2*np.maximum(den,1)),0)
    require(np.all(np.abs(offset)<=32),"refinement out of range")
    return dict(tex=tex,peak=peak,refined=refined,offset=offset,
                best_gain=np.maximum(less,more)-mid,curvature=den,central=mid)


def sideband(left,right):
    """Scores and alerts only. Search indices and alternate disparity never exit."""
    l=left[:,1::2,2:9:2].astype(np.int16)
    r=right[:,1::2].astype(np.int16)
    gl=np.diff(l,axis=2)
    gr=r[:,:,2:]-r[:,:,:-2]
    indices=6+2*np.arange(3)[None,:]-np.arange(7)[:,None]
    costs=np.abs(gl[:,:,None,:]-gr[:,:,indices]).sum(3,dtype=np.int16)
    all_costs=costs.sum(1,dtype=np.int16)
    near=all_costs[:,2:5].min(1)
    remote=all_costs[:,[0,1,5,6]].min(1)
    upper=costs[:,:2].sum(1,dtype=np.int16)
    lower=costs[:,3:].sum(1,dtype=np.int16)
    t=upper[:,2]-upper[:,4]
    b=lower[:,2]-lower[:,4]
    opposed=((t>24)&(b< -24)) | ((t< -24)&(b>24))
    mag=np.abs(gl).sum((1,2),dtype=np.int16)
    risk=((near+60>=remote).astype("u1") | ((remote+60<near).astype("u1")<<1)
         | (((mag<=15)|(near>=mag)).astype("u1")<<2) | (opposed.astype("u1")<<3))
    direction=np.where(opposed,np.sign(b-t),0)
    return dict(local=near,remote=remote,risk=risk,split_direction=direction)


def r2(left,right,y,x,d):
    left=np.lib.stride_tricks.sliding_window_view(left,(11,11))
    right=np.lib.stride_tricks.sliding_window_view(right,(11,13))
    return left[y-5,x-5],right[y-5,x-d-6]


def replay(left,right,y,x,q,conf,*,still):
    """Infer possible R2 centres from *observed* output and replay them.

    Demand an exact output code for the active lane. Fallback outputs carry
    the original median. At half steps two neighbours might both fit. Such
    observations remain in the old gates and have no sideband classification.
    """
    q=q.astype(np.int32)
    refined=(conf&128)!=0
    d0=(q+32)//64
    tied=refined & (q%64==32)
    require(q.shape==conf.shape==x.shape==y.shape and np.all((q>0)&(q<6144)),
            "unexpected Q6 selection")
    require(np.all((x>=7)&(x<left.shape[1]-6)&(y>=5)&(y<left.shape[0]-5)),
            "clipped test region")

    def option(index,d):
        active=(d>0)&(d<96)&(x[index]>=d+6)
        # The safe address for disabled lanes never contributes a score.
        a,b=r2(left,right,y[index],x[index],np.where(active,d,1))
        values=curve(a,b)
        for name,value in values.items():
            value[~active]=0
        ok=(values["refined"]==refined[index])
        ok &= (~refined[index]) | (q[index]==d*64+values["offset"])
        if still:
            ok &= values["tex"]==((conf[index]&64)!=0)
        values.update(sideband(a,b))
        # Additional telemetry independent of the proposed sideband.
        al=a.astype(np.int16)
        values.update(d=d,possible=ok,active=active,
                      dx=np.abs(al[:,:,2:]-al[:,:,:-2]).sum((1,2)),
                      dy=np.abs(al[:,2:,:]-al[:,:-2,:]).sum((1,2)))
        return values

    selected=option(slice(None),d0)
    ambiguous=np.zeros_like(refined)
    if tied.any():
        where=np.flatnonzero(tied)
        alternate=option(where,d0[where]-1)
        both=selected["possible"][where]&alternate["possible"]
        ambiguous[where]=both
        replace=~selected["possible"][where]&alternate["possible"]
        for name,dest in selected.items():
            dest[where[replace]]=alternate[name][replace]
    selected["ambiguous"]=ambiguous
    selected["assessed"]=(selected["possible"] & selected["active"]
                         & ~ambiguous & (selected["d"]>=4)
                         & (selected["d"]<=92) & ((conf&0x12)==2))
    return selected
