"""Unit tests (no services): TerminalBenchSandbox's saved-snapshot hooks, the
protocol tvverify check-graph --snapshots uses (correctness/tvverify/snapshots.py)."""

import asyncio
import json

import httpx

from tvcache_workloads.bash.sandbox import COLD_PREFIX, SAVED_RECORDS, SandboxConfig, TerminalBenchSandbox


def sandbox_with(replies):
    seen = []

    def handle(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append((request.url.path, body))
        reply = replies.get(request.url.path, {})
        if callable(reply):
            return reply(body)
        return httpx.Response(200, json=reply)

    config = SandboxConfig(manager_url="http://manager:9901", transport=httpx.MockTransport(handle))
    return TerminalBenchSandbox.with_config(config), seen


def write_records(directory, ids):
    (directory / SAVED_RECORDS).write_text(json.dumps({"snapshots": [{"snapshot_id": i} for i in ids]}))


def test_save_posts_the_directory(tmp_path):
    Sandbox, seen = sandbox_with({"/save_snapshots": {"snapshots": 2, "images": 3, "bytes": 10, "unknown": []}})
    result = asyncio.run(Sandbox.save_snapshots(str(tmp_path)))
    assert result["snapshots"] == 2 and seen == [("/save_snapshots", {"dir": str(tmp_path)})]


def test_load_reports_cold_handles_as_the_dump_holds_them(tmp_path):
    write_records(tmp_path, ["snap_a", "snap_b", "snap_c"])
    Sandbox, seen = sandbox_with({"/load_snapshots": {"snapshots": 2, "missing": ["snap_b"]}})
    result = asyncio.run(Sandbox.load_snapshots(str(tmp_path)))
    assert seen == [("/load_snapshots", {"dir": str(tmp_path)})]
    assert result == {
        "snapshots": 2,
        "missing": [COLD_PREFIX + "snap_b"],
        "handles": [COLD_PREFIX + "snap_a", COLD_PREFIX + "snap_c"],
    }


def test_unload_deletes_every_saved_snapshot_and_ignores_unknown_ones(tmp_path):
    write_records(tmp_path, ["snap_a", "snap_gone"])

    def delete(body):
        if body["snapshot_id"] == "snap_gone":
            return httpx.Response(404, json={"error": "unknown snapshot"})
        return httpx.Response(200, json={"status": "deleted"})

    Sandbox, seen = sandbox_with({"/delete_snapshot": delete})
    asyncio.run(Sandbox.unload_snapshots(str(tmp_path)))
    assert [body["snapshot_id"] for _, body in seen] == ["snap_a", "snap_gone"]


def test_the_hooks_satisfy_tvverify(tmp_path):
    from tvverify import snapshots

    write_records(tmp_path, ["snap_a"])
    Sandbox, _ = sandbox_with({"/load_snapshots": {"snapshots": 1, "missing": []}})
    assert snapshots.supports(Sandbox, "save_snapshots") and snapshots.supports(Sandbox, "unload_snapshots")
    loaded = asyncio.run(snapshots.load(Sandbox, str(tmp_path)))
    assert loaded.count == 1 and loaded.available()(COLD_PREFIX + "snap_a")
    assert not loaded.available()("tb-parked:t1")  # a parked snapshot never survives a save
