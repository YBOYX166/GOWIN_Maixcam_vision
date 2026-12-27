"""Check the state shown beside each completed draw, separately from source FPS."""

from geometry_v11.v20.clocked import Clocked
from geometry_v11.panels import need


class StatusScreen(Clocked):
    """Instrument only the isolated optical replay and leave OP20 unchanged."""
    async def _page(self, req):
        need(self._synthetic, "synthetic_only")
        response = await super()._page(req)
        text = response.text
        marker = "send([id,'draw',arrival,now,t]);"
        start = "const labels=["
        need(text.count(marker)==text.count(start)==1, "unexpected_renderer")
        # The previous packet may already be withdrawn by a later negative
        # observation. Confirm both the UI string and this particular draw.
        text = text.replace(start, "globalThis.__pg200DrawLabels=[];\n "+start)
        response.text = text.replace(marker, """
   const shown=labels.indexOf($('state').textContent);
   globalThis.__pg200DrawLabels.push([id,t,(flags&3),shown===1||shown===3?shown:0,
                                     f.serial>cut]);
   if(globalThis.__pg200DrawLabels.length>2500)throw Error('history limit');
   """+marker)
        return response


def audit(live, js, labels, trace, report):
    """Compare monotonic host clocks together, browser timestamps only together."""
    drawn = [t["seq"] for t in js]
    k = len(live)
    seq = list(range(1,k+1))
    host = {t["seq"]:t for t in live}
    complete = [t["seq"] for t in live]==seq==drawn
    complete &= len(labels)==k and k>0
    draws, stale, hidden = [], [], []
    # Browser sends time as a JSON number both here and in the OP20 ACK.
    for item, ack in zip(labels,js):
        index,t,flags,state,allowed = item
        if index!=ack["seq"] or t!=ack["browser_done"] or index not in host:
            complete=False
            continue
        r=host[index]
        declared=3 if r["selected"] else 1 if r["valid"] else 0
        if (flags!=declared or state not in (0,1,3) or type(allowed) is not bool
                or state!=(declared if allowed else 0)):
            stale.append(index)
        if state:
            draws.append((index,state))
        elif declared:
            hidden.append(index)
    permit = {r[0]:r[1:] for r in trace["track_permits"]}
    done = dict(trace["track_done"])
    path = {r[0]:r[1] for r in trace["track"]}
    checked = (len(permit)==len(trace["track_permits"])
               and [v[0] for v in trace["track_done"]]==seq
               and [v[0] for v in trace["track"]]==seq)
    result = report["hands_free"]
    stop = report["source"]["stop"]
    limit = js[-1]["ack"]
    steps = result["session"]["events"] if result["session"] else []
    decision = {t["visit"]:t for t in report["decisions"]}
    active = {t["visit"]:t["eligible"] for t in report["decisions"]}
    timely = (len(decision)==len(steps)==len(report["decisions"])
              and all(row["ready"]<=stop for row in decision.values()))
    for i,e in enumerate(steps,1):
        row=decision.get(i)
        if (not row or row["first"]!=e["first"] or row["start"]>row["ready"]
                or not e["stationary"] and (active[i] or row["reason"]!="moving_stop")):
            checked=False
    evidence=result["tracking"] or {}
    last = steps[-1]["last"] if len(steps)==3 else None
    compatible=bool(last and evidence.get("compatible") and evidence.get("chain_still_observed")
                    and evidence.get("request")==[[v["first"],v["last"]] for v in steps]
                    and all(e["stationary"] and not e["incomplete"] for e in steps))
    active_visit={t[0]:t[2] for t in trace["observer"]}
    for row in live:
        i=row["seq"]
        if row["valid"] or row["selected"]:
            visit=active_visit.get(i,0)
            if not (active.get(visit) and decision[visit]["ready"]<=row["accepted"]
                    and 0<visit<=len(steps) and steps[visit-1]["stationary"]
                    and not steps[visit-1]["incomplete"]):
                checked=False
        if (not row["selected"] and i not in permit):
            continue
        if not compatible or i not in permit or i not in done or i<last or path.get(i) is None:
            checked=False
            continue
        chain,when,due=permit[i]
        if not ((report.get("report") or {}).get("accepted")
                and when==done[i] and when<=due and when<=row["accepted"]
                and path[i]==path.get(last)==chain
                and result["proof_ready"] is not None
                and result["proof_ready"]<=when and row["combined"]):
            checked=False
    first=trace["spans"]
    chronological=complete and len(first)==len(js) and all(
        r["tick"]==v["tick"] and r["complete"]==v["complete"] and
        s["first"]<=v["complete"]<=v["decoded"]<=v["accepted"]<=r["opened"]
        and v["accepted"]<=v["delivered"] and r["opened"]<=r["sent"]<=r["ack"]
        for v,r,s in zip(live,js,first))
    times=list(done.values())
    return dict(label_records=complete and not stale, label_errors=stale,
                canvas_flags=sum(bool(s) for _,s in draws),
                canvas_joint=sum(s==3 for _,s in draws), preempted=hidden,
                causal=chronological, current_witness=checked, compatible=compatible,
                decisions_in_window=timely, tracking_by_ack=bool(times and max(times)<=limit),
                tracking_tail_ms=1000.*max(0.,max(times,default=limit)-limit),
                decision_tail_ms=1000.*max(0.,max((r["ready"] for r in decision.values()),
                                                 default=stop)-stop))
