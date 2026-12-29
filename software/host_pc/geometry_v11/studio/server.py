"""Local-only viewer. An ordinal is the only offline selector. No pixel upload API."""
from http.server import ThreadingHTTPServer
from pathlib import Path
import re
import socket
import struct
import time
from urllib.parse import urlsplit, parse_qs
from ..dashboard import Handler as Base, encode
from . import gauge,guide_session
from .. import measure


HERE = Path(__file__).resolve().parent
ASSETS = {"": ("index.html", "text/html"), "studio.css": ("studio.css", "text/css"),
          "q6-heat.js": ("q6-heat.js", "text/javascript"),
          "xyz.js": ("xyz.js", "text/javascript"),
          "frame-packet.js": ("frame-packet.js", "text/javascript"),
          "live-reader.js": ("live-reader.js", "text/javascript"),
          "gauge.js": ("gauge.js", "text/javascript"),
          "ruler.js": ("ruler.js", "text/javascript"), "ruler.css": ("ruler.css", "text/css"),
          "packing.js": ("packing.js", "text/javascript"),
          "location-proof.js": ("location-proof.js", "text/javascript"),
          "target-search.js": ("target-search.js", "text/javascript"),
          "studio.js": ("studio.js", "text/javascript"), "space.js": ("space.js", "text/javascript")}


class Web(Base):
    def same_origin(self):
        h = self.headers
        return (len(h.get_all("Host", [])) == 1 and "http://"+h.get("Host", "") == self.server.origin
                and len(h.get_all("Sec-Fetch-Site", [])) <= 1 and len(h.get_all("Origin", [])) <= 1
                and h.get("Sec-Fetch-Site", "none") in ("same-origin", "none")
                and h.get("Origin", self.server.origin) == self.server.origin)

    def authorized(self):
        return self.same_origin() and self.headers.get_all("X-OmniStereo", []) == ["studio-v11"]

    def send(self, data, raw=None):
        if data is None:
            return self.reply(204, "text/plain")
        blob = encode(data)
        if raw is None:
            return self.reply(200, "application/json", blob)
        self.reply(200, "application/octet-stream", struct.pack("<I", len(blob))+blob, raw)

    def send_split(self, meta, pair):
        """Expose a scheduling hint, never a replacement for body verification."""
        key = meta.get("key", "")
        raw, xyz = pair
        if (not re.fullmatch(r"[0-9a-f]{8}-[0-9a-f]{16}-[0-9a-f]{8}", key)
                or not meta.get("live") or meta.get("frame", {}).get("epoch") != 99
                or len(raw) != 640*480*7 or len(xyz) != 1599*64):
            return self.reply(500, "text/plain")
        blob = encode(meta)
        header = struct.pack("<I", len(blob))+blob
        self.send_response(200)
        if self.close_connection:
            self.send_header("Connection", "close")
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(len(header)+len(raw)+len(xyz)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Content-Security-Policy",
                         "default-src 'none'; base-uri 'none'; frame-ancestors 'none'")
        self.send_header("X-OmniStereo-Frame", key)
        self.end_headers()
        self.wfile.write(header)
        self.wfile.write(raw)
        self.wfile.write(xyz)
        return True

    def do_GET(self):
        if not self.same_origin():
            return self.reply(403, "text/plain")
        path = urlsplit(self.path)
        if path.path in self.server.assets:
            mime, data = self.server.assets[path.path]
            return self.reply(200, mime, data)
        if path.path == "/favicon.ico":
            return self.reply(204, "text/plain")
        if not self.authorized():
            return self.reply(403, "text/plain")
        params = parse_qs(path.query)
        stream, desk, history = self.server.stream, self.server.desk, self.server.history
        if path.path == "/about":
            supports = getattr(desk, "supports_target", None)
            return self.send(dict(name="OmniStereo-Studio", version=1, physical=stream is not None,
                                  target_available=stream is not None and callable(supports) and supports() is True,
                                  catalog=history is not None, motion=self.server.trial is not None))
        if path.path == "/bench-clock" and stream and getattr(stream, "profiler", None) is not None:
            return self.send(dict(qpc=time.perf_counter(), session=stream.profiler.begin))
        if path.path == "/live" and stream:
            split = params.get("lead") == ["1"]
            meta, raw = stream.head(params.get("after", [""])[0], with_points="split" if split else True)
            if split and isinstance(raw, tuple):
                if not self.send_split(meta, raw):
                    return
            else:
                self.send(meta, raw)
            if raw:
                stream.sent += 1
            return
        if path.path == "/state" and desk:
            return self.send(desk.status())
        if path.path == "/observation" and desk:
            return self.send(*desk.read(params.get("id", [""])[0]))
        if path.path == "/archive" and history:
            return self.send(history.index())
        if path.path == "/sample" and history:
            q = params.get("n", [""])[0]
            if re.fullmatch("[0-9]{1,3}", q):
                return self.send(*history.entry(int(q)))
        return self.reply(404, "text/plain")

    def do_POST(self):
        h = self.headers
        if (not self.authorized() or h.get("Origin") != self.server.origin or
                h.get_all("Content-Length", []) != ["0"] or "Transfer-Encoding" in h):
            self.close_connection = True
            return self.reply(403, "text/plain")
        desk = self.server.desk
        if self.path.startswith("/motion/") and self.server.trial is not None:
            if self.path == "/motion/start":
                return self.send(self.server.trial.start())
            match = re.fullmatch(r"/motion/(pulse|stop)/([1-9][0-9]{0,8})",self.path)
            if not match:
                return self.reply(404, "text/plain")
            return self.send(self.server.trial.dispatch(match[1],int(match[2])))
        if self.path.startswith("/ruler/"):
            match=re.fullmatch(r"/ruler/(?:(open)/(camera|[0-9]{1,2})|(hint-face|hint-corner|corner|face|release))",
                               self.path)
            if not match:return self.reply(404,"text/plain")
            tag=h.get_all("X-Guide",[])
            taps=h.get_all("X-Pixels",[])
            action=match[1] or match[3]
            if (len(tag)!=int(action!="open") or len(taps)!=int(action in ("face","corner")) or
                (tag and not guide_session.TOKEN.fullmatch(tag[0])) or
                (taps and not guide_session.PIXELS.fullmatch(taps[0]))):
                return self.reply(400,"text/plain")
            try:
                return self.send(*self.server.ruler.dispatch(action,match[2] or tag[0],taps[0] if taps else ""))
            except measure.NUMERIC as exc:
                why=str(exc) if isinstance(exc,ValueError) else "guide_solver"
                if not re.fullmatch(r"[a-z0-9_]{1,56}",why):why="guide_solver"
                return self.send(dict(phase="rejected",reason=why))
            except (OSError,RuntimeError):
                return self.send(dict(phase="rejected",reason="guide_inputs"))
        if self.path.startswith("/target/") and self.server.gauge is not None:
            match = re.fullmatch(r"/target/(?:(read|fit|reset)|(probe|add|validate)/(18|24))",self.path)
            if not match:return self.reply(404,"text/plain")
            op = match[1] or match[2]
            pitch = int(match[3]) if match[3] else None
            try:
                report = self.server.gauge.invoke(op,pitch)
            except measure.NUMERIC as exc:
                code = str(exc) if isinstance(exc,ValueError) else "grid_solver"
                if not re.fullmatch(r"[a-z0-9_]{1,52}",code): code="grid_solver"
                report = dict(phase="rejected",reason=code)
            return self.send(report)
        if self.path == "/first-view" and desk and self.server.stream:
            if h.get_all("X-Upright") != ["confirmed"]:
                return self.reply(400, "text/plain")
            from ..v20.first_view import live
            try:
                suggestion = live.current(self.server.stream)
            except measure.NUMERIC + (KeyError, TypeError, OverflowError):
                suggestion = dict(phase="unavailable")
            return self.send(suggestion)
        if self.path == "/repeat" and desk:
            if h.get_all("X-Upright") != ["confirmed"] or any(
                    len(h.get_all(k) or []) != 1 for k in ("X-Observation", "X-Series")):
                return self.reply(400, "text/plain")
            try:
                receipt = desk.keep(h["X-Observation"], h["X-Series"])
                if receipt.get("feedback") is True:
                    from ..v20.stop_advice import notice
                    receipt = notice.attach(receipt, desk, h["X-Observation"])
                return self.send(receipt)
            except ValueError as exc:
                return self.send(dict(phase="rejected", reason=str(exc)[:80]))
        if not desk or self.path not in {"/do/"+s for s in desk.modes}:
            return self.reply(404, "text/plain")
        try:
            return self.send(desk.start(self.path[4:], h.get("X-Front")))
        except ValueError as exc:
            return self.send(dict(phase="rejected", reason=str(exc)[:80]))


class Server(ThreadingHTTPServer):
    allow_reuse_address = False
    daemon_threads = True

    def __init__(self, stream, desk, history, port=18615, *, trial=None):
        self.trial = trial if stream is not None else None
        self.stream = stream
        self.ruler = guide_session.Session(stream,history)
        self.gauge = gauge.Survey(stream) if stream is not None else None
        self.desk = desk
        self.history = history
        self.assets = {"/"+key: (kind+"; charset=utf-8", (HERE/name).read_bytes())
                       for key, (name, kind) in ASSETS.items()}
        super().__init__(("127.0.0.1", port), Web)
        self.origin = "http://127.0.0.1:"+str(self.server_port)
        self.timeout = .12

    def service_actions(self):
        self.ruler.expire()
        if self.gauge:self.gauge.expire()

    def handle_request(self):
        self.service_actions()
        return super().handle_request()

    def server_bind(self):
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()
