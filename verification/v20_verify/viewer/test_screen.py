"""Web sink integrity: entire RGBA frame, hidden duplicates and stale model."""

from pathlib import Path
import sys
import hashlib
import time
import unittest
import json
import dataclasses
import urllib.request
import urllib.error
from headless_viewer import browser

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fixture import TEST, w, np
from geometry_v11.v20.viewer import Latest, palette


def scene():
    q = (
        (np.arange(w.HEIGHT * w.WIDTH, dtype=np.uint32) % 6144)
        .reshape(w.HEIGHT, w.WIDTH)
        .astype("<u2")
    )
    mask = (q % 7) != 0
    q[::7, ::5] = 65535
    mask &= q < 6144
    gray = ((q % 16) * 17).astype("u1")
    conf = 2 * mask.astype("u1")
    for p in (q, conf, mask, gray):
        p.flags.writeable = False
    return dict(q=q, conf=conf, trusted=mask, preview=gray, pixels=None)


def emission(raw, i):
    now = time.perf_counter()
    return w.Frame(
        dataclasses.replace(TEST, peer=("127.0.0.1", 39000)),
        i,
        i * 648712,
        0,
        865,
        865,
        0,
        0,
        0,
        0,
        now - 0.023,
        now,
        0,
        **raw
    )


def code(raw, gray):
    if gray:
        rgba = np.repeat(raw["preview"][:, :, None], 4, axis=2)
        rgba[:, :, 3] = 255
    else:
        q = np.where(raw["trusted"], raw["q"], 0)
        rgba = np.frombuffer(palette(), "u1").reshape(-1, 4)[q]
    return hashlib.sha256(rgba).hexdigest()


class Screen(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.buffers = scene()

    def test_separate_origin(self):
        f = emission(self.buffers, 1)
        with self.assertRaises(ValueError):
            Latest().simulation(f)
        with self.assertRaises(ValueError):
            Latest(synthetic=True).simulation(
                dataclasses.replace(
                    f, profile=dataclasses.replace(f.profile, peer=("192.0.2.1", 30501))
                )
            )

    def test_clock(self):
        sink = Latest(synthetic=True)
        sink.simulation(emission(self.buffers, 1))
        with self.assertRaisesRegex(ValueError, "replayed_exposure"):
            sink.simulation(emission(self.buffers, 1))
        self.assertEqual(sink.events["no_viewer"], 1)

    def test_projection(self):
        raw = self.buffers
        with Latest(synthetic=True) as server:
            http = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            for url in (server.url + "screen", server.url + "?other"):
                with self.assertRaises(urllib.error.HTTPError) as r:
                    http.open(url, timeout=3)
                self.assertEqual(r.exception.code, 403 if "screen" in url else 404)
            with browser(server) as read:
                for i in (1, 2):
                    if i == 2:
                        self.assertEqual(read("toggle"), "changed")
                        self.wait(lambda: server._gray)
                    server.simulation(emission(raw, i), True)
                    self.wait(lambda: len(server.records) == i)
                    self.assertEqual(server.records[-1]["status"], "draw")
                    seq, sha, wid, h, kind, status = json.loads(read("sample"))
                    self.assertEqual([seq, wid, h], ["#" + str(i), 1280, 720])
                    self.assertIn("视差" if i == 1 else "左目亮度", kind)
                    self.assertEqual(sha, code(raw, i == 2))
                time.sleep(0.19)
                self.assertIn("没有新帧", json.loads(read("sample"))[-1])
                server.simulation(
                    dataclasses.replace(emission(raw, 3), complete_s=time.perf_counter() - 1)
                )
                self.wait(lambda: server.events["expired"] > 0)
                self.assertEqual(server.events["draw"], 2)
                self.assertEqual(server.events["sent"], 2)

    def wait(self, test):
        deadline = time.monotonic() + 3.0
        while not test() and time.monotonic() < deadline:
            time.sleep(0.005)
        self.assertTrue(test())


if __name__ == "__main__":
    unittest.main()
