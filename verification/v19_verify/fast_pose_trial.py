"""Offline, explicitly compiled Differential.step trial. No station installation."""
from copy import copy
import ctypes as ct
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess as sp
import tempfile
import time
from types import SimpleNamespace

if __name__ == "__main__":
    from track_limits import restrict
    cpu = restrict()

from dev_roll import np, ROOT
from geometry_v11.v19.tracked_fit import Differential, POSE


SOURCE = ROOT/"software/host_pc/geometry_v11/v19/pose_kernel.cpp"
MAX_ROWS = 8192


def build(*, scalar=False):
    """One throwaway native build. Never search for or replace a production DLL."""
    folder = ROOT/".sim_out/v19"
    if folder.resolve()!=folder:
        raise ValueError("redirected output")
    folder.mkdir(exist_ok=True,parents=True)
    out = Path(tempfile.mkdtemp(prefix="fast_pose_trial-",dir=folder))
    compiler = shutil.which("g++") or str(Path(os.getenv("PG200_MINGW","D:/computer/mingw64/bin"))/"g++.exe")
    compiler = Path(compiler).resolve(strict=True)
    windows = os.name=="nt"
    target = out/("trial.dll" if windows else "trial.so")
    env = dict(os.environ,TMPDIR=str(out),TEMP=str(out),TMP=str(out),
               PATH=os.pathsep.join([str(compiler.parent),os.environ["PATH"]]))
    opts = ["-std=c++17","-O3","-shared","-fno-fast-math","-fno-math-errno","-ffp-contract=off"]
    opts += ["-static","-static-libgcc","-static-libstdc++"] if windows else ["-fPIC"]
    # Respect both the processor and OS vector context support detected by NumPy.
    core = getattr(np,"_core",None) or np.core
    features = getattr(core,"_multiarray_umath",None)
    avx = not scalar and getattr(features,"__cpu_features__",{}).get("AVX2",False)
    if avx:
        opts.append("-mavx2")
    sp.run([str(compiler),*opts,str(SOURCE),"-o",str(target)],cwd=out,env=env,
           check=True,timeout=90,creationflags=getattr(sp,"CREATE_NO_WINDOW",0))
    lib = ct.CDLL(str(target))  # Release the GIL for the whole 3 + 3 solve.
    lib.pose_trial.argtypes = [ct.c_int]+[ct.c_void_p]*7
    lib.pose_trial.restype = ct.c_int
    return SimpleNamespace(lib=lib,folder=out,options=opts,source=sha256(SOURCE.read_bytes()).hexdigest(),
                           binary=sha256(target.read_bytes()).hexdigest())


def checked(a,shape):
    if (type(a) is not np.ndarray or a.dtype!=np.float64 or a.shape!=shape or
            not a.flags.aligned or not a.flags.c_contiguous):
        raise ValueError("expected aligned contiguous float64 input")
    return a


class Plan:
    """One immutable calibration. Rebuild on reacquisition. No pixel history."""
    def __init__(self, binary, reference):
        self.lib = binary.lib
        self.solve = self.lib.pose_trial
        self.reference = reference
        engine = reference.engine
        self.source = engine.jac
        if type(self.source) is not np.ndarray or self.source.ndim!=2:
            raise ValueError("expected matrix")
        n = self.n = len(self.source)
        if not 9<=n<=MAX_ROWS:
            raise ValueError("row count outside trial range")
        self.rows = checked(self.source,(n,9)).copy()
        self.columns = self.rows.T.copy(order="C")
        reg = checked(engine.reg,(9,9))
        if not np.array_equal(reference.orientation,reg[np.ix_(POSE,POSE)]):
            raise ValueError("modified pose regularizer")
        self.params = (checked(reference.calibration,(n,)).copy(),
                       checked(engine.soft,(n,)).copy(), reg.copy())
        self.orientation = checked(reference.orientation,(5,5)).copy()
        for a in (*self.params,self.rows,self.columns,self.orientation):
            if not np.isfinite(a).all():
                raise ValueError("nonfinite calibration")
            a.flags.writeable=False
        self.static = tuple(a.ctypes.data for a in self.params)

    def step(self, jac, errors, weights):
        # An updated pose has its own Jacobian. Even an in-place mutation of
        # the original input invalidates the prepacked columns.
        jac = checked(jac,(self.n,9))
        errors = checked(errors,(self.n,))
        weights = checked(weights,(self.n,))
        ref = self.reference
        for live, stored in zip((ref.calibration, ref.engine.soft, ref.engine.reg, ref.orientation),
                                (*self.params, self.orientation), strict=True):
            if not np.array_equal(checked(live,stored.shape), stored):
                raise ValueError("calibration changed, rebuild plan")
        cols = self.columns if jac is self.source and np.array_equal(jac,self.rows) else jac.T.copy(order="C")
        out = np.empty(9)
        status = self.solve(self.n,cols.ctypes.data,errors.ctypes.data,weights.ctypes.data,
                            *self.static,out.ctypes.data)
        if status:
            raise ValueError("native step rejected %d"%status)
        return out


def synthetic(n, seed):
    """A dense SPD prior exercises the off-diagonal orientation submatrix."""
    rng = np.random.default_rng(seed)
    jac = rng.standard_normal((n,9))
    a = rng.normal(0.,.2,(9,9))
    reg = np.diag(np.linspace(.35,2.4,9))+a.T@a
    soft = rng.uniform(.1,.9,n)
    ref = Differential.__new__(Differential)
    ref.engine = SimpleNamespace(jac=jac,soft=soft,reg=reg)
    ref.calibration = rng.normal(0.,.18,n)
    ref.orientation = reg[np.ix_(POSE,POSE)]
    errors = rng.normal(0.,.6,n)
    weights = rng.uniform(.1,6.,n)
    if n>=24:
        weights[::7]=0.
        errors[::7]=1010.  # Invalid Q6 sentinel. Zero support in both solves.
        errors[1::13]*=15.
    return ref,(jac,errors,weights)


def scene(binary):
    """Use the unmodified synthetic key search and final optical/Q6 checks."""
    from test_track_motion import Inputs, read
    from geometry_v11.v19.track_rigid import Register
    from geometry_v11.v19.track_remeasure import Measure

    src=Inputs(42)
    lock=src.key[0].lock
    original=lock.calibration
    native=Plan(binary,original)
    # Copies are local to this test. Neither the class nor the key is patched.
    baseline, candidate = copy(lock),copy(lock)
    baseline.calibration,candidate.calibration=copy(original),copy(original)
    cases = {"anchor":[], "reprojected":[]}
    changes = {"step_abs":0.,"side_mm":0.,"range_mm":0.,"relative_volume":0.,"corner_mm":0.,
               "native_px":0.,"contour_px":0.,"shift_px":0.}
    def record(jac,err,weights):
        stage = "anchor" if jac is original.engine.jac else "reprojected"
        cases[stage].append((jac,err,weights))
        base = original.step(jac,err,weights)
        native_step = native.step(jac,err,weights)
        changes["step_abs"] = max(changes["step_abs"], float(np.max(abs(base-native_step))))
        np.testing.assert_allclose(native_step,base,rtol=1.e-9,atol=1.e-10)
        return base
    baseline.calibration.step=record
    candidate.calibration.step=native.step

    def frame(render, fault=None):
        a=read(src.emit(render,fault))
        return tuple(np.ascontiguousarray(a[k]) for k in ("left","right","disp_q","conf"))

    def compare(a,b):
        for name,k in (("side_mm","dims"),("range_mm","rig_range_mm"),("corner_mm","corners"),
                       ("relative_volume","volume_cm3")):
            diff=float(np.max(np.abs(np.asarray(a[k])-np.asarray(b[k]))))
            if name=="relative_volume":
                diff/=a[k]
            changes[name]=max(changes[name],diff)
        if a["fresh"] is not True or b["fresh"] is not True or a["method"]!=b["method"]:
            raise AssertionError("freshness changed")
        before,after=a["evidence"],b["evidence"]
        for k in ("native_px","contour_px","shift_px"):
            changes[k]=max(changes[k],float(abs(before[k]-after[k])))
        for k in ("lines","measured","registration_px","differential","peak_change"):
            if not np.array_equal(before[k],after[k]):
                raise AssertionError("changed observation: "+k)

    for _ in range(6):
        data=frame(src.fixed)
        first=baseline.update(data[:2],*data[2:])
        compare(first,candidate.update(data[:2],*data[2:]))
    register=Register(data[:2],original.engine,first)
    checks=Measure(baseline),Measure(candidate)
    for shift in (3,-3,7,-6,10):
        data=frame(src.scene.render(shift))
        search=register.propose(data[:2],np.asarray(first["corners"]))
        compare(*(c.check(search,data[:2],*data[2:]) for c in checks))

    faults = {}
    for fault in ("right","occlusion","no_confidence","no_depth","nearer","local","close_patch","flat"):
        data=frame(src.fixed,fault)
        reasons=[]
        for d in (lock,candidate):
            try:
                d.update(data[:2],*data[2:])
            except ValueError as exc:
                reasons.append(str(exc))
        if len(reasons)!=2 or reasons[0]!=reasons[1]:
            raise AssertionError("inconsistent rejection on "+fault)
        faults[fault]=reasons[0]
    if max(changes.values())>1.e-7:
        raise AssertionError("geometry difference")
    return original,native,cases,dict(max_difference=changes,rejections=faults)


def win_thread_cycles():
    """GetThreadTimes is too coarse on Windows for sub-ms blocks."""
    read=ct.WinDLL("kernel32",use_last_error=True).QueryThreadCycleTime
    read.argtypes=[ct.c_void_p,ct.POINTER(ct.c_ulonglong)]
    read.restype=ct.c_int
    value=ct.c_ulonglong()
    def clock():
        if not read(-2,ct.byref(value)):  # GetCurrentThread pseudo-handle.
            raise ct.WinError(ct.get_last_error())
        return value.value
    return clock


def bench(ref, plan, cases, rounds):
    """Matched interleaved blocks, one CPU. Wall time includes Python + FFI."""
    fn=ref.step,plan.step
    if not cases or rounds<1:
        raise ValueError("benchmark requires samples")
    for args in cases:
        np.testing.assert_allclose(plan.step(*args),ref.step(*args),rtol=1.e-9,atol=1.e-10)
    ns=time.perf_counter_ns
    windows=os.name=="nt"
    thread=win_thread_cycles() if windows else time.thread_time_ns
    measured=[[],[]]
    ticks=[0,0]
    for block in range(rounds):
        for index in (block%2,1-block%2):
            call=fn[index]
            start=thread()
            for k in range(32):
                args=cases[(k+block*32)%len(cases)]
                stamp=ns()
                call(*args)
                measured[index].append(ns()-stamp)
            ticks[index]+=thread()-start
    result = dict(calls=rounds*32,rows=plan.n,observations=len(cases))
    for i,label in enumerate(("numpy","trial")):
        q=np.percentile(np.asarray(measured[i])*.001,[50,95,99,100])
        result[label]=dict(wall_us_p50_p95_p99_max=q.round(3).tolist())
        if windows:
            result[label]["thread_cycles_per_call"]=round(ticks[i]/len(measured[i]))
        else:
            result[label]["thread_cpu_us_per_call"]=round(ticks[i]*.001/len(measured[i]),3)
    return result


def run(cpu):
    binary=build()
    report=dict(single_cpu=cpu,synthetic_only=True,options=binary.options,
                numpy=np.__version__,driver_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                reference_sha256=sha256((ROOT/"software/host_pc/geometry_v11/v19/tracked_fit.py").read_bytes()).hexdigest(),
                source_sha256=binary.source,binary_sha256=binary.binary)
    ref,args=synthetic(2378,274)
    report["synthetic"]=bench(ref,Plan(binary,ref),[args],48)
    ref,plan,cases,report["equivalence"]=scene(binary)
    for label,samples in cases.items():
        report[label]=bench(ref,plan,samples,48)
    record=json.dumps(report,indent=2,allow_nan=False)
    with (binary.folder/"trial.json").open("x",encoding="utf8") as f:
        f.write(record+"\n")
    print(record)
    print(binary.folder)


if __name__=="__main__":
    run(cpu)
