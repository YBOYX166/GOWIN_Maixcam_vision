"""Exercise the checked two-ACK sender path without a live socket or GUI."""
import asyncio
from time import perf_counter
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from probe import codec, viewer, np, sys, HERE

sys.path.insert(0, str(HERE.parent / "requested"))
from receipts import StatusScreen


class Packed(codec.CompactView, StatusScreen):
    pass


class Test(unittest.IsolatedAsyncioTestCase):
    def test_origin(self):
        with self.assertRaisesRegex(ValueError, "synthetic_only"):
            Packed()

    async def test_hooks(self):
        screen = Packed(synthetic=True)
        screen._addr = "127.0.0.1:1"
        req = SimpleNamespace(host=screen._addr, remote="127.0.0.1", query_string="")
        page = await screen._page(req)
        self.assertIn("unpackTexture(data,backlog.length", page.text)
        self.assertIn("__pg200DrawLabels.push", page.text)
        self.assertEqual(page.text.count("send([id,'draw',arrival,now,t]);"), 1)
        self.assertIn("default-src 'none'", page.headers["Content-Security-Policy"])
        with self.assertRaisesRegex(ValueError, "unexpected_renderer"):
            codec.page("<html></html>")

    async def test_pending_unchanged_until_ack(self):
        # Use the real Latest._transmit, replacing only its final socket.
        from lz4.block import decompress
        from zlib import crc32

        screen = Packed(synthetic=True)
        screen._event = asyncio.Event()
        screen._event.set()
        q = np.full((720,1280), 1, "u2")
        valid = np.ones(q.shape, bool)
        valid[1, 1] = False
        gray = np.full(q.shape, 68, "u1")
        for a in q, valid, gray:
            a.flags.writeable = False
        f = viewer._Image(5, 123456, perf_counter(), q, valid, gray, True, True, True)
        screen._latest = f
        old = (123, 1., 2., 3., 1)
        pending = {4: old}
        sent = []

        class Dummy:
            closed = False

            async def send_bytes(self, payload):
                sent.append(payload)
                self.closed = True

        await asyncio.wait_for(screen._transmit(Dummy(), pending), .5)
        self.assertEqual(len(sent), 1)
        self.assertEqual(screen.events["sent"], 1)
        self.assertEqual(pending[4], old)
        self.assertEqual(pending[5][4], 0)
        self.assertEqual(pending[5][:2], (f.tick, f.complete))
        self.assertLessEqual(pending[5][2], pending[5][3])
        magic, n, checksum = codec.HEADER.unpack_from(sent[0])
        self.assertEqual(magic, b"OZ21")
        raw = decompress(sent[0][codec.HEADER.size:], uncompressed_size=n)
        self.assertEqual(checksum, crc32(raw))
        self.assertEqual(raw, viewer.encode(f, bytearray(codec.COLOR)))
        self.assertLess(screen.payload_stats["wire_bytes"], n)

    async def test_stale_or_mixed_cannot_send(self):
        pending = {5: (1234, 1., 1., 1., 0)}
        header = viewer.HEAD.pack(b"OP20", 1280, 720, 5, 1234, 0, 1., 4, 9, 921600)
        pipe = codec._Pipe(None, pending, lambda p: p, {})
        with patch.object(codec, "perf_counter", return_value=1.125):
            with self.assertRaisesRegex(ValueError, "texture_expired"):
                await pipe.send_bytes(header)
        pending[5] = (987, 1., 1., 1., 0)
        with self.assertRaisesRegex(ValueError, "wrong_stamp"):
            await pipe.send_bytes(header)


if __name__=="__main__":
    unittest.main()
