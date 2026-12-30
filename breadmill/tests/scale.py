"""Synthetic retrieval probe. Use a release semantic binary and TEST_CACHE with BGE.

Identical placeholder vectors exercise scan cost, not retrieval quality.
"""

import json
import os
import random
import socket
import sqlite3
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

with tempfile.TemporaryDirectory() as temp:
    root = Path(temp)
    (root / "cfg/breadsearch").mkdir(parents=True)
    (root / "docs").mkdir()
    (root / "cfg/breadsearch/config.toml").write_text(
        f'[index]\nroots=["{root}/docs"]\n[power]\nenabled=false\n[search]\nengine="hybrid"\n'
    )
    env = dict(
        os.environ,
        XDG_CACHE_HOME=os.environ["TEST_CACHE"],
        XDG_RUNTIME_DIR=temp,
        XDG_STATE_HOME=temp,
        XDG_CONFIG_HOME=temp + "/cfg",
    )
    p = subprocess.Popen([sys.argv[1], "serve"], env=env)

    def call(t, **kw):
        with socket.socket(socket.AF_UNIX) as s:
            s.settimeout(5)
            s.connect(str(root / "breadmill.sock"))
            s.sendall(json.dumps(dict(type=t, **kw)).encode() + b"\n")
            return json.loads(s.makefile().readline())

    try:
        for i in range(300):
            if (root / "breadmill.sock").exists():
                break
            time.sleep(0.01)
        assert call("load_model")["type"] == "ok"
        for i in range(300):
            if call("status")["model_ready"]:
                break
            time.sleep(0.05)
        assert call("status")["model_ready"]
        db = sqlite3.connect(next((root / "breadsearch").glob("*.sqlite")))
        rng = random.Random(1)
        blob = struct.pack("<384f", *(rng.uniform(-0.08, 0.08) for i in range(384)))
        prev = 0
        for n in [10000, 100000]:
            db.executemany(
                "insert into docs(id,root,path,title,body,stamp,hash,ready) values(?,?,?,?,?,?,?,1)",
                (
                    (
                        i,
                        str(root / "docs"),
                        f"{root}/docs/x{i}.txt",
                        f"x{i}.txt",
                        f"search report term{i}",
                        "1",
                        "1",
                    )
                    for i in range(prev + 1, n + 1)
                ),
            )
            db.executemany(
                "insert into passages values(?,0,6,?)",
                ((i, blob) for i in range(prev + 1, n + 1)),
            )
            db.commit()
            prev = n
            for q in ["term77", "report"]:
                ms = []
                modes = []
                reasons = []
                for j in range(21):
                    t = time.monotonic()
                    result = call("query", query=q, limit=10)
                    assert result.get("hits"), result
                    reasons.append(result.get("degraded_reason"))
                    modes.append(result["mode"])
                    ms.append((time.monotonic() - t) * 1000)
                print(
                    n,
                    q,
                    "first ms",
                    round(ms[0], 2),
                    "warm p95",
                    round(sorted(ms[1:])[18], 2),
                    "modes",
                    {m: modes.count(m) for m in set(modes)},
                    "degraded",
                    sum(bool(x) for x in reasons),
                    flush=True,
                )
    finally:
        p.terminate()
        p.wait()
