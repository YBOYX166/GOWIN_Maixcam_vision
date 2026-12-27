"""Execute both real 720p page scripts in Node with a manual refresh clock."""
from base64 import b64encode
import asyncio
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]/"software/host_pc"))
from receipts import StatusScreen
from geometry_v11.v20 import compact_view as compact
from geometry_v11.v20.viewer import HEAD, W, H


class Packed(compact.CompactView, StatusScreen):
    pass


async def script(cls):
    screen = cls(synthetic=True)
    screen._addr = "127.0.0.1:1"
    mock = SimpleNamespace(host=screen._addr, remote="127.0.0.1", query_string="")
    page = (await screen._page(mock)).text
    return page.partition("<script>")[2].partition("</script>")[0]


def main():
    pack = compact.encoder()
    compressed = {}
    for seq in range(1, 5):
        for state in (0, 1, 3):
            data = HEAD.pack(b"OP20", W, H, seq, seq*648000, 0, .024*(seq-1),
                             12 | state, 1, W*H) + bytes([seq])*(W*H)
            block = pack(data)
            if block[:4] != b"OZ21":
                raise AssertionError("missing compression")
            compressed[f"{seq}-{state}"] = b64encode(block).decode("ascii")
    request = dict(plain=asyncio.run(script(StatusScreen)), packed=asyncio.run(script(Packed)),
                   frames=compressed)
    subprocess.run(["node", "--max-old-space-size=48", str(HERE/"display_step.cjs")],
                   input=json.dumps(request).encode("ascii"), check=True)


if __name__ == "__main__":
    main()
