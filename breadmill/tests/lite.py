"""Isolated backend smoke and latency probe. Pass a binary, then lexical/hybrid/legacy."""

import json
import os
import socket
import sqlite3
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

binary, engine = sys.argv[1:]


def call(kind, **fields):
    with socket.socket(socket.AF_UNIX) as client:
        client.settimeout(5)
        client.connect(str(root / "breadmill.sock"))
        client.sendall(json.dumps(dict(type=kind, **fields)).encode() + b"\n")
        return json.loads(client.makefile().readline())


def wait_for(check):
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError("daemon stopped")
        try:
            if check():
                return
        except (FileNotFoundError, ConnectionRefusedError):
            pass
        time.sleep(0.05)
    raise AssertionError(call("status"))


def query(text):
    return call("query", query=text, limit=10)


def pss():
    pid = process.pid
    children = set()
    for path in Path(f"/proc/{pid}/task").glob("*/children"):
        children.update(path.read_text().split())
    return (
        sum(
            int(line.split()[1])
            for p in [pid, *children]
            for line in Path(f"/proc/{p}/smaps_rollup").read_text().splitlines()
            if line.startswith("Pss:")
        )
        / 1024
    )


with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    docs = root / "docs"
    docs.mkdir()
    cfg = root / "config/breadsearch"
    cfg.mkdir(parents=True)
    (cfg / "config.toml").write_text(f'''[index]
roots = ["{docs}"]
excludes = ["{docs}/private"]
[power]
run_on_battery = true
[search]
engine = "{engine}"
limit = 2
idle_seconds = 3
''')
    env = dict(
        os.environ,
        XDG_RUNTIME_DIR=tmp,
        XDG_CONFIG_HOME=str(cfg.parent),
        XDG_STATE_HOME=str(root / "state"),
        XDG_CACHE_HOME=os.environ.get("TEST_CACHE", str(root / "cache")),
    )
    for iteration in range(2):
        process = subprocess.Popen([binary, "serve"], env=env)
        try:
            wait_for(lambda: call("status")["type"] == "status_info")
            if iteration:
                assert query("replacement")["hits"]
                (docs / "config.txt").unlink()
                wait_for(lambda: not query("replacement")["hits"])
                break
            if engine == "legacy":
                wait_for(lambda: call("status")["model_ready"])
            (docs / "private").mkdir()
            (docs / "private/hidden.txt").write_text("confidential")
            (docs / "config.txt").write_text(
                "tenancy termination eviction landlord apartment contract. "
                + "garden " * 950
                + "Ω tailneedle"
            )
            (docs / "guide.md").write_text("cooking pancakes butter flour eggs")
            wait_for(lambda: call("status")["indexed"] >= 2)
            if engine == "hybrid":
                wait_for(lambda: call("status")["semantic_coverage"] == 1)
                db = next((root / "state/breadsearch").glob("*.sqlite"))
                with sqlite3.connect(db) as conn:
                    assert (
                        conn.execute("select count(*) from passages").fetchone()[0] >= 4
                    )
                res = query("end my lease")
                assert (
                    res["mode"] == "hybrid" and res["hits"][0]["title"] == "config.txt"
                ), res
            times = []
            for _ in range(30):
                start = time.perf_counter()
                result = query("tailneedle")
                times.append((time.perf_counter() - start) * 1000)
            print(
                engine,
                "warm tree MiB",
                round(pss(), 1),
                "p95 ms",
                round(statistics.quantiles(times, n=20)[18], 2),
                result.get("mode"),
                flush=True,
            )
            if engine == "legacy":
                break
            assert result["hits"][0]["title"] == "config.txt", result
            assert call("status")["indexed"] == 2
            if engine == "hybrid":
                wait_for(lambda: call("status")["in_flight"] == 0)
                assert call("unload_model")["type"] == "ok"
                assert not call("status")["model_ready"]
                print("unloaded MiB", round(pss(), 1))
                cold = query("config.txt")
                assert cold["mode"] == "lexical" and cold["hits"]
                wait_for(lambda: call("status")["model_ready"])
                wait_for(lambda: not call("status")["model_ready"])
                assert call("load_model")["type"] == "ok"
                wait_for(lambda: call("status")["model_ready"])
            else:
                assert call("load_model")["type"] == "error"
                assert not query("confidential")["hits"]
            (docs / "guide.md").unlink()
            (docs / "config.txt").write_text("replacement")
            wait_for(
                lambda: (
                    call("status")["indexed"] == 1
                    and any(
                        h["snippet"] == "replacement"
                        for h in query("replacement")["hits"]
                    )
                )
            )
            if engine == "hybrid":
                wait_for(lambda: call("status")["pending"] == 0)
                with sqlite3.connect(db) as conn:
                    assert (
                        conn.execute("select count(*) from passages").fetchone()[0] == 1
                    )
            else:
                assert not query("tailneedle")["hits"]
        finally:
            process.terminate()
            process.wait(timeout=5)
