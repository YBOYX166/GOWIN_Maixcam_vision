"""Opt-in loopback OP20 transport for synthetic 720p trials.

No change to sensor packets, solver inputs, LIVE timestamps or ACK format.
An independent LZ4 block wraps an entire OP20 message, never a previous
frame. The receiver must reconstruct the identical bytes, including the
trust plane. Skip incompressible messages. lz4 is an optional dependency.
"""
from collections import Counter
from pathlib import Path
from struct import Struct
from time import perf_counter
from zlib import crc32

from ..viewer import AGE, W, H, HEAD
from ...panels import need


HEADER = Struct("<4sII")
GRAY = HEAD.size + W * H
COLOR = GRAY + W * H // 8


def encoder():
    import lz4.block

    def pack(packet):
        n = len(packet)
        need(n in (COLOR, GRAY) and packet[:4] == b"OP20", "need_exact_view")
        block = lz4.block.compress(packet, mode="fast", acceleration=2, store_size=False)
        # Leave small savings on the table to avoid extra CRC and JS work.
        if 8 * (len(block) + HEADER.size) >= 7 * n:
            return packet
        return HEADER.pack(b"OZ21", n, crc32(packet)) + block

    return pack


def page(text):
    original = "if(!valid||data.byteLength<52)"
    decoder = Path(__file__).with_name("unpack.js").read_text(encoding="utf-8")
    key = "function binary(data,arrival) {"
    need(text.count(original) == text.count(key) == 1 and "</script" not in decoder.lower(),
         "unexpected_renderer")
    prefix = """if(backlog.length>=2)throw Error('待画帧过多');
   data=unpackTexture(data,backlog.length ? backlog[0].words.buffer : null);
   """
    return text.replace(key, decoder + "\n const unpackTexture=makeTextureReader();\n " + key
                        ).replace(original, prefix + original)


class _Pipe:
    """Adapter for Latest._transmit. No task, queue, buffer or extra wait."""

    def __init__(self, ws, pending, pack, counts):
        self.ws, self.pending, self.pack, self.counts = ws, pending, pack, counts

    @property
    def closed(self):
        return self.ws.closed

    async def send_bytes(self, packet):
        # Called only by the ordinary two-credit TX coroutine, after OP20
        # checks. No await until the final send, so the ACK can't preempt us.
        _, _, _, seq, tick, _, complete, _, _, _ = HEAD.unpack_from(packet)
        old = self.pending[seq]
        need((tick, complete) == old[:2], "wrong_stamp")
        output = self.pack(packet)
        now = perf_counter()
        need(0 <= now - complete <= AGE, "texture_expired_during_encoding")
        self.pending[seq] = (*old[:3], now, old[4])
        self.counts["frames"] += 1
        self.counts["packed"] += int(output is not packet)
        self.counts["raw_bytes"] += len(packet)
        self.counts["wire_bytes"] += len(output)
        await self.ws.send_bytes(output)


class CompactView:
    """Mixin before a synthetic SmoothLatest/Clocked subclass; loopback only."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        need(self._synthetic is True, "synthetic_only")
        self._pack = encoder()
        self.payload_stats = Counter()

    async def _page(self, req):
        reply = await super()._page(req)
        reply.text = page(reply.text)
        return reply

    async def _transmit(self, ws, pending):
        return await super()._transmit(_Pipe(ws, pending, self._pack, self.payload_stats), pending)
