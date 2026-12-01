"""Training and verification apart: save-graph writes a manifest (graph +
snapshots + sandbox + tool call), and check-graph verifies it later, after
the process that built the trie and held its snapshots is gone."""

import json
from types import SimpleNamespace

import pytest
from tvclient import tool_call as tvclient_calls

from tvverify.adapters.base import TEST_KEY
from tvverify.compare.base import ExactComparator
from tvverify.compare.normalizers import NormalizedComparator
from tvverify.adapters.generic import GenericAdapter, load_class
from tvverify.adapters.mock_fs import SAVED_SNAPSHOTS, ToyCall, ToyFsSandbox
from tvverify.bundle import SCHEMA, main_save, read_manifest
from tvverify.check import main_graph
from tvverify.report import render
from tvverify.selftest import main as cli
from tvverify.snapshots import LoadedSnapshots

from test_check_graph import save_dump

SANDBOX = "tvverify.adapters.mock_fs:ToyFsSandbox"
TOOL_CALL = "tvverify.adapters.mock_fs:ToyCall"


class PartialSandbox(ToyFsSandbox):
    """Loads every saved snapshot but the first, and says so."""

    @classmethod
    async def load_snapshots(cls, directory):
        result = await ToyFsSandbox.load_snapshots(directory)
        lost, kept = result["handles"][0], result["handles"][1:]
        ToyFsSandbox.snapshots.pop(lost)
        return {"snapshots": len(kept), "missing": [lost], "handles": kept}


class NoHooksSandbox(ToyFsSandbox):
    save_snapshots = None
    load_snapshots = None
    unload_snapshots = None


def train(server, tmp_path, **save_kw) -> dict:
    """A 'training job': rollouts through the cache, then save-graph. Returns
    the manifest. The caller then forgets the snapshots, like a new process."""
    save_dump(server.port, tmp_path)
    assert ToyFsSandbox.snapshots, "the rollouts should have taken snapshots"
    args = dict(dump=str(tmp_path / "dump.json"), port=None, host="127.0.0.1", sandbox=SANDBOX,
                tool_call=TOOL_CALL, adapter=None, compare="exact", snapshots=str(tmp_path / "snapshots"),
                producer="test", out=str(tmp_path / "graph.json"))
    assert main_save(SimpleNamespace(**{**args, **save_kw})) == 0
    return json.loads((tmp_path / "graph.json").read_text())


def check_args(tmp_path, **kw):
    base = dict(bundle=None, dump=None, snapshots=None, sandbox=None, tool_call=None, adapter=None, compare=None,
                task=None, max_replay_nodes=20, no_snapshots=False, keep_snapshots=False, seed=0, replays=2,
                json=str(tmp_path / "result.json"))
    return SimpleNamespace(**{**base, **kw})


def result(tmp_path) -> dict:
    return json.loads((tmp_path / "result.json").read_text())


def test_manifest_names_the_four_inputs(server, tmp_path):
    with ToyFsSandbox.isolated():
        manifest = train(server, tmp_path)
    assert manifest["schema"] == SCHEMA
    assert (manifest["dump"], manifest["snapshots"]) == ("dump.json", "snapshots")  # relative: nothing copied
    assert (manifest["sandbox"], manifest["tool_call"]) == (SANDBOX, TOOL_CALL)
    assert manifest["dump_shape"] in ("plain", "contracted")  # whichever server the tests found
    assert manifest["tasks"]["cg"]["number_of_nodes"] > 0
    assert manifest["snapshots_saved"]["snapshots"] > 0
    bundle = read_manifest(str(tmp_path))  # a directory means its graph.json
    assert bundle.dump == tmp_path / "dump.json" and bundle.snapshots == tmp_path / "snapshots"


def test_bundle_round_trip_checks_the_saved_snapshots(server, tmp_path):
    with ToyFsSandbox.isolated():
        train(server, tmp_path)
        saved = set(json.loads((tmp_path / "snapshots" / SAVED_SNAPSHOTS).read_text())["snapshots"])
        ToyFsSandbox.reset()  # the training process is gone, and its snapshots with it
        status = cli(["check-graph", "--bundle", str(tmp_path / "graph.json"), "--json", str(tmp_path / "result.json")])
        assert status == 0
        assert not saved & set(ToyFsSandbox.snapshots)  # unloaded again afterwards
    out = result(tmp_path)
    task = out["tasks"][0]
    assert task["bugs"] == [] and task["snapshots_checked"] is True
    assert task["state_checked"] == task["state_matched"] > 0  # C2a ran on the loaded snapshots
    assert out["inputs"]["snapshots_loaded"] == len(saved) and out["inputs"]["snapshots_missing"] == []
    assert out["inputs"]["sandbox"] == SANDBOX and "snapshot_fallback_reason" not in out["inputs"]
    assert f"{len(saved)} saved snapshots loaded" in render([str(tmp_path / "result.json")])


def test_explicit_classes_without_an_adapter(server, tmp_path):
    with ToyFsSandbox.isolated():
        train(server, tmp_path)
        ToyFsSandbox.reset()
        args = check_args(tmp_path, dump=str(tmp_path / "dump.json"), snapshots=str(tmp_path / "snapshots"),
                          sandbox=SANDBOX, tool_call=TOOL_CALL)
        assert main_graph(args) == 0
    assert result(tmp_path)["tasks"][0]["state_checked"] > 0


def test_tampered_saved_snapshot_is_a_bug(server, tmp_path):
    with ToyFsSandbox.isolated():
        train(server, tmp_path)
        path = tmp_path / "snapshots" / SAVED_SNAPSHOTS
        saved = json.loads(path.read_text())
        for state in saved["snapshots"].values():
            state["files"]["/planted"] = "not from any replay"
        path.write_text(json.dumps(saved))
        ToyFsSandbox.reset()
        assert main_graph(check_args(tmp_path, bundle=str(tmp_path / "graph.json"))) == 1
    codes = {(b["criterion"], b["code"]) for b in result(tmp_path)["tasks"][0]["bugs"]}
    assert ("C2a", "snapshot_state_differs") in codes


def test_missing_snapshot_directory_checks_outputs_only(server, tmp_path):
    with ToyFsSandbox.isolated():
        train(server, tmp_path)
        (tmp_path / "snapshots" / SAVED_SNAPSHOTS).unlink()
        (tmp_path / "snapshots").rmdir()
        ToyFsSandbox.reset()
        assert main_graph(check_args(tmp_path, bundle=str(tmp_path / "graph.json"))) == 0
    out = result(tmp_path)
    assert out["tasks"][0]["snapshots_checked"] is False
    assert "no snapshot directory" in out["inputs"]["snapshot_fallback_reason"]
    assert "snapshots not checked (no snapshot directory" in render([str(tmp_path / "result.json")])


def test_a_snapshot_that_did_not_load_is_skipped_not_a_bug(server, tmp_path):
    with ToyFsSandbox.isolated():
        train(server, tmp_path)
        ToyFsSandbox.reset()
        args = check_args(tmp_path, bundle=str(tmp_path / "graph.json"), sandbox="test_graph_bundle:PartialSandbox")
        assert main_graph(args) == 0
    out = result(tmp_path)
    task = out["tasks"][0]
    assert task["bugs"] == [] and len(out["inputs"]["snapshots_missing"]) == 1
    owned = out["inputs"]["snapshots_loaded"]
    assert task["state_checked"] <= owned  # the lost one was not compared


def test_sandbox_without_hooks_checks_outputs_only(server, tmp_path):
    with ToyFsSandbox.isolated():
        train(server, tmp_path)
        ToyFsSandbox.reset()
        args = check_args(tmp_path, bundle=str(tmp_path / "graph.json"), sandbox="test_graph_bundle:NoHooksSandbox")
        assert main_graph(args) == 0
    out = result(tmp_path)
    assert out["tasks"][0]["snapshots_checked"] is False
    assert "has no load_snapshots()" in out["inputs"]["snapshot_fallback_reason"]


def test_save_graph_without_snapshot_hooks_still_writes_the_manifest(server, tmp_path):
    with ToyFsSandbox.isolated():
        manifest = train(server, tmp_path, sandbox="test_graph_bundle:NoHooksSandbox")
    assert manifest["snapshots"] is None and "save_snapshots" in manifest["snapshots_error"]


def test_inputs_are_required(tmp_path):
    with pytest.raises(SystemExit, match="--dump or --bundle"):
        main_graph(check_args(tmp_path))
    (tmp_path / "dump.json").write_text("{}")
    with pytest.raises(SystemExit, match="--sandbox and --tool-call"):
        main_graph(check_args(tmp_path, dump=str(tmp_path / "dump.json"), sandbox=SANDBOX))


def test_generic_adapter_rebuilds_calls_and_compares():
    adapter = GenericAdapter(ToyFsSandbox, ToyCall, comparator="normalized")
    call = ToyCall("write", "a", "x")
    assert adapter.tool_call_from_key(call.serialize()).serialize() == call.serialize()
    assert adapter.is_stateful(call.serialize()) and not adapter.is_stateful(ToyCall("ls").serialize())
    assert isinstance(adapter.comparator_for(TEST_KEY), ExactComparator)  # the reward must match exactly
    assert isinstance(adapter.comparator_for(call.serialize()), NormalizedComparator)
    assert isinstance(adapter.tool_call_from_key(TEST_KEY), tvclient_calls.TestToolCall)
    assert load_class("tvverify.adapters.mock_fs:ToyFsSandbox.root_image_id") == "toyfs-root"


def test_loaded_snapshots_availability():
    assert LoadedSnapshots(2, ["b"], {"a", "c"}).available()("a")
    assert not LoadedSnapshots(2, ["b"], {"a", "c"}).available()("b")
    assert not LoadedSnapshots(2, ["b"]).available()("b") and LoadedSnapshots(2, ["b"]).available()("z")


def test_check_graph_runs_in_a_process_of_its_own(server, tmp_path):
    """The real separation: the 'training' process saves and forgets; a new
    process has only the files, yet checks the snapshots."""
    import subprocess
    import sys

    with ToyFsSandbox.isolated():
        train(server, tmp_path)
    proc = subprocess.run(
        [sys.executable, "-m", "tvverify", "check-graph", "--bundle", str(tmp_path / "graph.json"),
         "--json", str(tmp_path / "result.json")],
        capture_output=True, text=True, timeout=120,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "snapshots: " in proc.stdout and "loaded from" in proc.stdout
    task = result(tmp_path)["tasks"][0]
    assert task["bugs"] == [] and task["state_checked"] == task["state_matched"] > 0
