"""Analytic 13-variable linearisation for three-stop diagnostic fits.

The independent finite-difference branch is still available as the oracle.
The matching, measurements and transfer verification remain the same.
"""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json

import numpy as np
from scipy.optimize import least_squares
from ... import measure
from ...panels import need
from .. import constrained as reference, hd, hd_probe, faceprint, still_fast
from ..constrained.ground import Ground, describe
from .jacobian import jacobian


def functions(layout, visits, cam, network=None):
    fb = cam["fx"]*cam["baseline_mm"]
    sigma = max(.85, .004*layout.above)
    mass = None
    if network is not None:
        faceprint.informative(network)
        mass = np.concatenate([np.full(4*len(t.p), np.sqrt(min(1.,20./len(t.p))))
                               for t in network.pairs])

    def residual(p):
        vertices = layout.vertices(p)
        parts = [np.array([(p[3]-layout.above)/sigma])]
        parts.extend(o.discrepancy(v,fb) for o,v in zip(visits,vertices,strict=True))
        if network is not None:
            e = network.errors(layout.print_state(p))
            parts.append(mass*e*np.sqrt(2./(1.+np.hypot(1.,e/.35))))
        return np.concatenate(parts)

    def derivative(p):
        return jacobian(layout,visits,fb,sigma,network,mass,p)

    return residual,derivative


def fit(layout, visits, cam, start, network=None, *, batched=False, checkpoint=None):
    residual,derivative = functions(layout,visits,cam,network)
    if batched:
        from .stencil import Columns
        columns = Columns(layout,visits,cam,network,residual)
        residual,derivative = columns.residual,columns.jacobian
    if checkpoint is not None:
        objective,gradient = residual,derivative

        def residual(p):
            checkpoint()
            return objective(p)

        def derivative(p):
            checkpoint()
            return gradient(p)
    out = least_squares(residual,start,jac=derivative,x_scale="jac",max_nfev=32,ftol=1.e-7)
    need(out.success and np.isfinite(out.x).all(),"non_convergent")
    mag = np.linalg.norm(out.jac,axis=0)
    need(min(mag)>1.e-9,"missing_observable_axis")
    cond = np.linalg.cond(out.jac/mag)
    need(cond<1.e4,"ill_conditioned")
    covariance = np.linalg.inv(out.jac.T @ out.jac)
    return out.x, dict(evaluations=out.nfev,conditional_axis_mm=np.sqrt(np.diag(covariance)[:3]),
                       condition=cond,cost=out.cost)


def solve(visits,cam, *, all_stages, batched=False, quick_print=False, checkpoint=None):
    # Reassociation warps and quantizes the raw images. Very small numerical
    # changes can alter its point set. Keep the original solver upstream of
    # both training passes, then differentiate the final fixed observations.
    from functools import partial
    final = partial(fit,checkpoint=checkpoint)
    if batched:
        early = partial(final,batched=True)
    else:
        early = final if all_stages else reference.ground.fit

    def associate(layout,p,eyes):
        if checkpoint is not None:
            checkpoint()
        if quick_print:
            from .. import print_fast
            return print_fast.print_net(layout,p,cam,eyes,checkpoint=checkpoint)
        return layout.print_net(p,cam,eyes)

    if checkpoint is not None:
        checkpoint()
    try:
        layout = Ground.make(visits)
        p,trace = early(layout,visits,cam,layout.start)
        shape = dict(reason="ok",trace=[trace],**describe(layout,p,visits,cam))
    except measure.NUMERIC as ex:
        return dict(shape=dict(reason=str(ex)[:96],candidates=[]),
                    linked=dict(reason="missing_shape",candidates=[]))
    steps,contacts = [],[]
    try:
        for stage in (early,final):
            net = associate(layout,p,[v.train for v in visits])
            contacts.append(net.trace())
            p,trace = stage(layout,visits,cam,p,net)
            steps.append(trace)
        linked = dict(reason="ok",associations=contacts,trace=steps,
                      **describe(layout,p,visits,cam))
    except measure.NUMERIC as ex:
        return dict(shape=shape,linked=dict(reason=str(ex)[:96],associations=contacts,candidates=[]))
    try:
        check = associate(layout,p,[v.check for v in visits])
        if checkpoint is not None:
            checkpoint()
        linked["print_check"] = faceprint.confirm(check,layout.print_state(p))
        linked["transfer"] = "ok"
    except measure.NUMERIC as ex:
        linked["transfer"] = str(ex)[:96]
    return dict(shape=shape,linked=linked)


def freeze(visits, *, confirmed, same_support, all_stages=False, parallel_check=False,
           batched=False, isolated_usage=None, quick_print=False, checkpoint=None):
    need(confirmed is True and same_support is True,"witness_required")
    need(type(all_stages) is bool and type(parallel_check) is bool
         and type(batched) is bool and not (all_stages and batched),"linearization_mode")
    need(isolated_usage is None or (parallel_check and type(isolated_usage) is dict
         and not isolated_usage),"identity_usage")
    need(len(visits)==3,"three_static_visits_required")
    need(type(quick_print) is bool and (checkpoint is None or callable(checkpoint)),"fit_schedule")
    if checkpoint is not None:
        checkpoint()
    cam = hd_probe.camera(visits[0].cam,require_hd=True)
    need(all(k.cam==cam for k in visits),"sensor_changed")
    keys = [s for k in visits for s in k.signatures]
    need(len(set(keys))==len(keys)==48,"reused_exposure")
    slots = [still_fast._Residuals(v) for v in visits]

    def fit_slots():
        return solve(slots,cam,all_stages=all_stages,batched=batched,
                     checkpoint=checkpoint,quick_print=quick_print)

    try:
        if parallel_check:
            # Reads the three independent seeds and the second half of each
            # burst. No access to shared dimensions or future LIVE frames.
            with ThreadPoolExecutor(1,thread_name_prefix="original_views") as worker:
                if isolated_usage is None:
                    identity_job = worker.submit(reference._identity,tuple(visits),cam)
                else:
                    from . import local_witness
                    identity_job = worker.submit(local_witness.check,tuple(visits),cam,isolated_usage)
                # On withdrawal the executor still joins the independent
                # witness. The previous worker may not outlive its session.
                fits = fit_slots()
                identity = identity_job.result()
        else:
            fits = fit_slots()
            if checkpoint is not None:
                checkpoint()
            identity = reference._identity(visits,cam)
        if checkpoint is not None:
            checkpoint()
    finally:
        for v in slots:
            v.recent.clear()
    body = dict(cam=cam,fits=fits,independent=[v.describe() for v in visits],
                continuity=identity,diagnostic_only=True,
                linearization="analytic_13" if all_stages else "fixed_pairs_13")
    raw = json.dumps(hd._plain(body),sort_keys=True,allow_nan=False,separators=(",",":")).encode()
    return reference.Plan(raw,sha256(raw).hexdigest())
