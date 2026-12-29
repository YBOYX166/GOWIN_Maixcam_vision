"""Request contract for the isolated target action. No socket or pixel buffers."""
from email.message import Message
import json
from pathlib import Path
from types import SimpleNamespace as NS
import site
import sys
from unittest import TestCase, main

if sys.flags.no_user_site and site.getusersitepackages() not in sys.path:
    # OpenCV may be installed separately from the system NumPy/SciPy.
    sys.path.append(site.getusersitepackages())
sys.path.insert(0, str(Path(__file__).resolve().parents[3]/"software/host_pc"))
from geometry_v11.studio import server


class Routes(TestCase):
    def setUp(self):
        self.started = []
        self.state = dict(phase="running", mode="target", request="one")
        self.desk = NS(modes=("measure", "target"), supports_target=lambda: True,
                       start=self.start, status=lambda: self.state, read=self.read)
        self.site = NS(origin="http://127.0.0.1:18615", desk=self.desk, stream=object(),
                       trial=None, history=None, assets={}, gauge=None)

    def start(self, mode, token):
        self.started.append((mode, token))
        return dict(self.state, mode=mode)

    def read(self, request):
        if request != "one":
            return dict(error="expired_report"), None
        return dict(request=request, origin="inspection", live=False, mode="target"), b"end"

    def dispatch(self, path, *, post=False, origin=True):
        handler = object.__new__(server.Web)
        handler.server, handler.path = self.site, path
        handler.headers = headers = Message()
        headers["Host"] = "127.0.0.1:18615"
        headers["X-OmniStereo"] = "studio-v11"
        if origin:
            headers["Origin"] = self.site.origin
        headers["Content-Length"] = "0"
        replies = []
        handler.reply = lambda *args: replies.append(args)
        (handler.do_POST if post else handler.do_GET)()
        self.assertEqual(len(replies), 1)
        return replies[0]

    def test_capability(self):
        def about():
            code, mime, data = self.dispatch("/about")
            self.assertEqual((code, mime), (200, "application/json"))
            return json.loads(data)["target_available"]
        self.assertIs(about(), True)
        self.site.stream = None
        self.assertIs(about(), False)
        self.site.stream = object()
        self.desk.supports_target = lambda: False
        self.assertIs(about(), False)
        self.site.desk = NS()
        self.assertIs(about(), False)
        self.site.desk = None
        self.assertIs(about(), False)
        self.assertEqual(server.ASSETS["target-search.js"], ("target-search.js", "text/javascript"))

    def test_shared_start_state_observation_and_origin(self):
        self.assertEqual(self.dispatch("/do/target", post=True, origin=False)[0], 403)
        self.assertFalse(self.started)
        result = self.dispatch("/do/target", post=True)
        self.assertEqual(json.loads(result[2]), self.state)
        self.assertEqual(self.started, [("target", None)])
        self.state.update(phase="ready", has_report=True)
        self.assertEqual(json.loads(self.dispatch("/state")[2]), self.state)
        code, mime, header, raw = self.dispatch("/observation?id=one")
        self.assertEqual((code, mime, raw), (200, "application/octet-stream", b"end"))
        self.assertEqual(int.from_bytes(header[:4], "little"), len(header)-4)
        self.assertEqual(json.loads(header[4:])["mode"], "target")
        stale = self.dispatch("/observation?id=other")
        self.assertEqual(json.loads(stale[2]), dict(error="expired_report"))
        self.assertEqual(json.loads(self.dispatch("/do/measure", post=True)[2])["mode"], "measure")
        self.assertEqual(self.started[-1], ("measure", None))


if __name__ == "__main__":
    main()
