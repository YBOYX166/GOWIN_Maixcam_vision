"""Optional cadence control, retaining the same receiver, flags and ACKs."""

from pathlib import Path
from ..smooth import SmoothLatest
from ...panels import need


def compose(script):
    hook = Path(__file__).with_name("clock.js").read_text(encoding="utf8")
    need("</script" not in hook.lower(), "clock_script")
    for marker, replacement in (
        (
            "const stamp=()=>performance.now();",
            hook + "\n const plan=clockPlan();const stamp=()=>performance.now();",
        ),
        (
            "const f={id,chip,done,flags,arrival,transition,words:",
            # Advance the cadence even on a promotion. Only this exposure
            # loses its optional wait. A later negative still revokes it
            # before any queued frame can claim a measurement.
            "const due=plan(done,dt,!!previous&&d===1&&!overdue);\n"
            "   const promoted=(flags&3)>(previous ? previous.flags&3 : 0);\n"
            "   const f={id,chip,done,flags,arrival,transition,due,promoted,words:",
        ),
        ("!overdue&&!f.transition&&age>=0&&age<MIN_AGE", "!overdue&&!f.promoted&&age>=0&&now+zero<f.due"),
        ("N=W*H,MIN_AGE=16;", "N=W*H;"),
    ):
        need(script.count(marker) == 1, "unexpected_presentation_layer")
        script = script.replace(marker, replacement)
    return script


class Clocked(SmoothLatest):
    """A moving schedule on capture time. Transport freshness is unchanged."""

    async def _page(self, req):
        page = await super()._page(req)
        page.text = compose(page.text)
        return page
