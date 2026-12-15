"""Standalone acceptance test. Run with python -B. Never install hooks on import."""

import os
import sys


def deny(event, args):
    if event == "open":
        if args[2] & (os.O_APPEND | os.O_CREAT | os.O_TRUNC | os.O_RDWR | os.O_WRONLY):
            raise RuntimeError("Unexpected write")
    if event in {
        "socket.connect",
        "socket.getaddrinfo",
        "os.rename",
        "os.remove",
        "os.mkdir",
        "os.rmdir",
        "subprocess.Popen",
    }:
        raise RuntimeError("Forbidden: " + event)
    if event == "sqlite3.connect" and args[0] != ":memory:":
        raise RuntimeError("Unexpected disk database")


def run():
    import asyncio
    import trace_export as t
    import json

    def load(s):
        rows, meta = asyncio.run(t.load(s))
        report = t.summarize(s, rows, meta)
        for r in rows:
            json.dumps(r)
            json.dumps(t.compact(r))
        return rows, report

    rs, a = load("test")
    assert a["statuses"] == dict(VALID=368, ERROR=16, BLOCKED=6)
    assert a["raw_text_links"] == a["position_call_links"] == 979
    assert a["logged_generations"] == 475 and a["local_cache_hits"] == 504
    assert a["judge"]["requests"] == 203 and a["judge"]["logical"] == 307
    assert all(not r["judge"] for r in rs if r["variant"] == "probe")
    assert all(
        not r["judge"] and all(e["stage"] != "stage4_sealed" for e in r["commits"])
        for r in rs
        if r["status"] == "BLOCKED"
    )
    assert all(
        not any(c["stage"] in {"selector", "answerer"} for c in r["calls"])
        for r in rs
        if r["status"] == "BLOCKED"
    )
    assert sum(bool(r.get("checklist")) for r in rs) == 72
    assert (
        sum(
            c["stage"] == "answerer" and not c["cached"] for r in rs for c in r["calls"]
        )
        == 20
    )
    assert all(
        g["source"] == "deterministic"
        for r in rs
        for g in r["judge"].values()
        if g["attempt"] is None
    )
    for r in rs:
        if r["attempt"].get("repair"):
            assert (
                r["judge"]["repair"] and r["commits"][-1]["data"]["event"] == "repair"
            )
    panel = list(t.retrieval.cases(rs))
    assert len(panel) == 95 and all(not p["still_missing"] for p in panel)
    assert sum(bool(p["missing_hops"]) for p in panel) == 7
    assert any(not p["cited"] and p["missing_hops"] for p in panel)

    # A missing cache key must stop before the transport.
    class Miss:
        def cached(self, key):
            raise KeyError(key)

    try:
        asyncio.run(t.Capture(Miss()).ask("test", "offline", {}))
    except KeyError:
        pass
    else:
        raise AssertionError("missing generation was accepted")
    # Detect a changed seal even if the call's text still looks plausible.
    with t.ZipFile(t.score.TRACK2) as z:
        ledger = t.Archive(z.read("runs/frozen_test_v4pro/arms/main_with_gap/cache.db"))
    ledger.events = []
    s, k = next(iter(ledger.stages))
    try:
        ledger.write(s, k, {"tampered": True})
    except RuntimeError:
        pass
    else:
        raise AssertionError("altered stage was accepted")
    e10, b = load("e10")
    e13, c = load("e13")
    assert b["statuses"]["ERROR"] == 49 and c["statuses"]["ERROR"] == 26
    assert (
        b["settled_completed_nano_usd"] + c["settled_completed_nano_usd"] == 770294220
    )
    assert b["held_completed_nano_usd"] == 17030400
    assert sum(r["reused"] for r in e13) == 4
    assert all(r["prior_gap_source"] for r in e13 if r["arm"] == "G")
    assert all(
        any(q["arm"] == "V" and q["source"] == r["source"] for q in e13)
        for r in e13
        if r["reused"]
    )
    assert (
        sum(
            r["validator"]["error"] == "open required checklist item"
            for r in e10
            if r["variant"] == "effective" and r["method"] == "structured"
        )
        == 41
    )
    for s in ("e12", "e11"):
        rows, meta = load(s)
        if rows:
            assert meta["positions"] + meta["unassessed"] == meta["planned"]
        print(s, meta["positions"], meta["snapshot"])
    print(
        "PASS | archived and completed slots only | no network, file writes or disk SQLite connections"
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Cannot disable assertions")
    sys.addaudithook(deny)
    run()
