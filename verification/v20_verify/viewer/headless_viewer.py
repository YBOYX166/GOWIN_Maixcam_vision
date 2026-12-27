"""Offline tab lifecycle for the no-device Windows benchmark only."""

import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def browser(server):
    if not server._synthetic or not server.url.startswith("http://127.0.0.1:"):
        raise ValueError("synthetic_only")
    driver = Path(__file__).with_name("trial.cjs")
    env = dict(os.environ)
    if not env.get("NODE_PATH"):
        node = (
            Path.home() / ".cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules"
        )
        if node.is_dir():
            env["NODE_PATH"] = str(node)
    p = subprocess.Popen(
        ["node", str(driver)],
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        cwd=driver.parent,
        encoding="utf-8",
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    t = ThreadPoolExecutor(1)

    def read(cmd):
        p.stdin.write(cmd + "\n")
        p.stdin.flush()
        v = t.submit(p.stdout.readline).result(timeout=18).strip()
        if not v:
            raise RuntimeError("browser_closed")
        return v

    try:
        if read(server.url) != "ready" or not server.connected.wait(3):
            raise TimeoutError("display_start")
        yield read
        if read("stop") != "done" or p.wait(6):
            raise RuntimeError("browser_error")
    finally:
        if p.poll() is None:
            p.terminate()
            p.wait(4)
        p.stdin.close()
        p.stdout.close()
        t.shutdown()
