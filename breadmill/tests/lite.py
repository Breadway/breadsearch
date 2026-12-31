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
import zipfile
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


def check_unreadable_file():
    """An unreadable file is extracted again only when it changes or on a reindex."""

    def failures():
        return log.read_text().count("cannot read")

    def found(text, title):
        # Hybrid search always returns the nearest files, so look for this one.
        return any(h["title"] == title for h in query(text)["hits"])

    broken = docs / "broken.docx"
    broken.write_text("not a zip archive")
    wait_for(failures)
    time.sleep(1.5)
    before = failures()
    for name in ("first", "second"):
        # A directory moved into a root forces a full rescan, which finds its file.
        outside = root / name
        outside.mkdir()
        (outside / "note.txt").write_text(f"rescanmarker{name}")
        outside.rename(docs / name)
        wait_for(lambda name=name: found(f"rescanmarker{name}", "note.txt"))
        (docs / name).rename(outside)
        wait_for(lambda name=name: not found(f"rescanmarker{name}", "note.txt"))
    assert failures() == before, log.read_text()
    assert call("reindex")["type"] == "ok"
    wait_for(lambda: failures() > before)
    with zipfile.ZipFile(root / "fixed.docx", "w") as archive:
        archive.writestr("word/document.xml", "<a><t>repairedmarker</t></a>")
    (root / "fixed.docx").rename(broken)
    wait_for(lambda: found("repairedmarker", "broken.docx"))
    # Flags inside query text are words to search for, not engine options.
    cli = subprocess.run(
        [binary, "query", "absentword", "--rocm", "repairedmarker"],
        check=False,
        env=env,
        capture_output=True,
        text=True,
    )
    assert cli.returncode == 0 and "broken.docx" in cli.stdout, cli
    broken.unlink()
    wait_for(lambda: not found("repairedmarker", "broken.docx"))


def check_long_query(mode="lexical"):
    """Large files full of common words must not cost a long query its ranking."""
    text = "what happens to the environment when it gets hotter"
    filler = "what happens when it gets to the end of the day and then "
    big = [docs / f"big{i}.txt" for i in range(5)]
    # Lexical needs enough text to blow past the old snippet() deadline. Hybrid
    # embeds every file, so 45 KB each is enough to exercise slow ranking without
    # waiting minutes for backfill.
    repeats = 800 if mode == "hybrid" else 35000
    for path in big:
        path.write_text(filler * repeats)
    (docs / "climate.txt").write_text("the environment changes when it gets hotter")
    # Let the scanner read all of them before timing anything.
    wait_for(lambda: call("status")["indexed"] == 8)
    if mode == "hybrid":
        wait_for(
            lambda: call("status")["pending"] == 0 and call("status")["in_flight"] == 0
        )
    for _ in range(10):
        result = query(text)
        assert result["mode"] == mode, result
        assert result["degraded_reason"] is None, result["degraded_reason"]
        assert result["hits"][0]["title"] == "climate.txt", result
        assert "hotter" in result["hits"][0]["snippet"], result
    for path in [*big, docs / "climate.txt"]:
        path.unlink()
    wait_for(lambda: call("status")["indexed"] == 2)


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
        log = root / f"daemon-{iteration}.log"
        with log.open("w") as stream:
            process = subprocess.Popen([binary, "serve"], env=env, stderr=stream)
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
            check_unreadable_file()
            if engine == "lexical":
                check_long_query()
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
                check_long_query("hybrid")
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
