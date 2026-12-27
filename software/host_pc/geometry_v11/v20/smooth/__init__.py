"""One optional 720p console. OP20, WS, ACK and camera provenance are inherited.

Do not attach any renderer to a measurement gate. The new policy only changes
when a fresh, complete texture is painted and when its on-screen claim is
withdrawn. A stale picture remains clearly labelled and is never acknowledged
as another observation.
"""
from pathlib import Path
from ..viewer import Latest, AGE, H, W, HEAD
from ...panels import need


class SmoothLatest(Latest):
    """Local, single-client, full-resolution preview with bounded presentation.

    Use exactly like Latest. synthetic=False accepts validated LiveView objects
    only. The display samples never feed the solver or interact with hardware.
    """

    async def _page(self,req):
        response=await super()._page(req)
        # Keep the checked-in layout, all headers and all dispatch checks.
        document=response.text
        need(AGE==.120 and (W,H,HEAD.size)==(1280,720,52),"unexpected_profile")
        need(document.count("<script>")==1 and document.count("</script>")==1
             and 'width="1280" height="720"' in document,"viewer_changed")
        code=Path(__file__).with_name("present.js").read_text(encoding="utf-8")
        need("</script" not in code.lower(),"unexpected_markup")
        response.text=document.partition("<script>")[0]+"<script>\n"+code+"\n</script>"+document.partition("</script>")[2]
        return response
