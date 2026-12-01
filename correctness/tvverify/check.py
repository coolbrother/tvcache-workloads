"""`tvverify check` and `tvverify check-graph`: correctness checks on your own workload.

    python -m tvverify check --adapter my_pkg.my_workload:MyAdapter
    python -m tvverify check-graph --adapter my_pkg.my_workload:MyAdapter --dump dump.json

check suites:
  contract  your Sandbox behaves as the cache assumes (needs no server)
  cache     rollouts through the cache return what direct execution returns
  replay    every cached node matches a fresh-root replay (C1, C2a, C3)

check-graph runs the replay checks on a cache trie saved with DUMP_ALL (for
example after each epoch of a training run), on a budget of nodes per task.
Its inputs are the graph, the snapshots saved with it, a Sandbox class and a
ToolCall class: given one by one, or named by a manifest that save-graph
wrote (tvverify/bundle.py), so training and verification run separately:

    python -m tvverify check-graph --bundle $RUN/graph.json
    python -m tvverify check-graph --dump dump.json --snapshots snaps/ \
        --sandbox my_pkg.env:MySandbox --tool-call my_pkg.env:MyCall

Findings are bugs, noise (fresh replays of the same path disagree with each
other, so the tool is nondeterministic) or inconclusive (the replay itself
could not run). Only bugs and contract failures set a non-zero exit code.
"""

import asyncio
import importlib
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from tvverify.adapters.base import WorkloadAdapter
from tvverify.digest.schema import diff_digests
from tvverify.model.graph import GraphExport, export_task_graph, from_dumpall
from tvverify.replay.engine import ReplayEngine
from tvverify.testing.exact_vs_nocache import run_rollouts_vs_nocache
from tvverify.testing.sandbox_contract import run_contract
from tvverify.testing.server import RustServer
from tvverify.validators.findings import Finding
from tvverify.validators.offline import INCONCLUSIVE_CODES, OfflineValidator


def load_adapter(spec: str) -> WorkloadAdapter:
    """`package.module:ClassName` -> an adapter instance."""
    module_name, _, class_name = spec.partition(":")
    if not class_name:
        raise SystemExit(f"--adapter must look like package.module:ClassName, got {spec!r}")
    module = importlib.import_module(module_name)
    return getattr(module, class_name)()


async def _contract(adapter: WorkloadAdapter, seed: int) -> int:
    results = await run_contract(adapter, seed)
    for result in results:
        print(result)
    failed = [r for r in results if not r.ok]
    print(f"contract: {len(results) - len(failed)}/{len(results)} passed")
    return 1 if failed else 0


async def _classify(
    adapter, engine: ReplayEngine, findings: List[Finding], replays: int
) -> Tuple[List[Finding], List[Finding], List[Finding]]:
    """Splits findings into (bugs, noise, inconclusive).

    Inconclusive: the replay could not run, so it says nothing about the
    cache. Noise: a C1/C3 output mismatch where fresh replays of the same path
    disagree with each other (the tool is nondeterministic, so the cache
    cannot be blamed); the same for state and snapshot differences along a
    path that replays inconsistently, either in a call's output or in the
    state it leaves (a call such as `openssl genrsa -out f` prints the same
    thing every time but writes a random file). Anything else is a bug."""
    bugs: List[Finding] = []
    noise: List[Finding] = []
    inconclusive: List[Finding] = []

    async def disagrees(path: List[str], key: str) -> bool:
        outputs = [await engine.leaf_output(path, key) for _ in range(replays)]
        compare = adapter.comparator_for(key).compare
        return not all(compare(outputs[0], o, key=key).equal for o in outputs[1:])

    async def state_disagrees(path: List[str]) -> bool:
        digests = [await engine.state_digest(path) for _ in range(replays)]
        if digests[0] is None:  # no state_digest(): compare live sandboxes instead
            for _ in range(replays - 1):
                if not await engine.same_state(path, path):
                    return True
            return False
        return not all(d is not None and diff_digests(digests[0], d).equal_strict for d in digests[1:])

    for finding in findings:
        if finding.code in INCONCLUSIVE_CODES:
            inconclusive.append(finding)
            continue
        if not finding.path or replays < 2 or finding.criterion not in ("C1", "C2a", "C2m", "C3"):
            bugs.append(finding)
            continue
        path = list(finding.path)
        if finding.code == "output_mismatch":
            # the call whose cached value was wrong
            is_noise = await disagrees(path[:-1], path[-1])
        else:
            # a state or snapshot difference: noise if any call on the path
            # gives different outputs on different fresh replays
            is_noise = False
            for i in range(len(path)):
                if await disagrees(path[:i], path[i]):
                    is_noise = True
                    break
            # outputs can agree while the state does not
            is_noise = is_noise or await state_disagrees(path)
        (noise if is_noise else bugs).append(finding)
    return bugs, noise, inconclusive


def merged_nodes(graph: GraphExport) -> Tuple[List[str], List[str], List[str]]:
    """What graph contraction merged, as (merged calls, their nodes, those
    nodes' children). A merged node is listed under its first call; each
    other call it holds is an alias of that one (model/dump.py)."""
    aliases = sorted(n for n, node in graph.nodes.items() if node.alias_of)
    firsts = sorted({graph.nodes[n].alias_of for n in aliases})
    children = sorted({child.node_id for first in firsts for child in graph.children(first).values()})
    return aliases, firsts, children


def select_nodes(graph: GraphExport, budget: Optional[int], seed: int) -> List[str]:
    """The nodes to replay: all of them, or with a budget, merged nodes first
    (up to half the budget: the merged calls, then the nodes holding them,
    then their children), then the most-served half of what is left (cache
    hits plus resumes from their snapshot) and a seeded random sample of the
    rest. Without merged nodes the first step takes nothing."""
    nodes = [n for n in graph.nodes if n != graph.root_id]
    if budget is None or budget >= len(nodes):
        return nodes
    rng = random.Random(seed)
    merged: List[str] = []
    for tier in merged_nodes(graph):
        room = (budget + 1) // 2 - len(merged)
        merged += tier if len(tier) <= room else rng.sample(tier, max(room, 0))
    left = budget - len(merged)
    others = [n for n in nodes if n not in set(merged)]
    by_use = sorted(others, key=lambda n: (-(graph.nodes[n].hits + graph.nodes[n].lpm_hits), n))
    top = [n for n in by_use[: (left + 1) // 2] if graph.nodes[n].hits + graph.nodes[n].lpm_hits > 0]
    chosen = set(top)
    rest = [n for n in others if n not in chosen]
    return merged + top + rng.sample(rest, left - len(top))


async def _replay(
    adapter: WorkloadAdapter,
    task_id: str,
    graph: GraphExport,
    *,
    replays: int,
    nodes: Optional[List[str]] = None,
    check_snapshots: bool = True,
    snapshot_available=None,
    quiescent: bool = True,
) -> dict:
    # memoize=False: real sandboxes are not assumed deterministic.
    engine = ReplayEngine(adapter, task_id, memoize=False)
    validator = OfflineValidator(adapter, engine, check_snapshots=check_snapshots, snapshot_available=snapshot_available)
    report = await validator.run(graph, nodes=nodes, quiescent=quiescent)
    bugs, noise, inconclusive = await _classify(adapter, engine, report.findings, replays)
    replayed = report.checked.get("nodes_replayed", 0)
    # Whose state was compared with a replay and matched: a snapshot against
    # its path (C2a), a merged call against its node's first call (C2m). A
    # node with any finding (bug, noise or inconclusive) does not count.
    flagged = {f.node_id for f in report.findings if f.node_id}
    state_matched = validator.state_checked - flagged
    aliases, firsts, children = merged_nodes(graph)
    checked = set(nodes) if nodes is not None else set(graph.nodes) - {graph.root_id}
    merged = {
        "nodes": len(firsts),
        "calls": len(aliases),
        "calls_checked": len(checked & set(aliases)),
        "calls_equivalent": len(state_matched & set(aliases)),
        "nodes_and_children_replayed": len(checked & (set(firsts) | set(children))),
    }
    print(f"replay {task_id}: {'PASS' if not bugs else f'FAIL ({len(bugs)} bugs)'}, {len(noise)} noise, "
          f"{len(inconclusive)} inconclusive, {replayed}/{len(graph.nodes) - 1} nodes replayed")
    for f in bugs[:10]:
        print("   BUG  ", str(f)[:300])
    for f in noise[:5]:
        print("   noise", str(f)[:300])
    for f in inconclusive[:5]:
        print("   inconclusive", str(f)[:300])
    return {
        "task": task_id,
        "nodes_total": len(graph.nodes) - 1,
        "nodes_replayed": replayed,
        "state_checked": len(validator.state_checked),
        "state_matched": len(state_matched),
        "merged": merged,
        "snapshots_checked": check_snapshots,
        "executions": engine.stats.executions,
        "bugs": [asdict(f) for f in bugs],
        "noise": [asdict(f) for f in noise],
        "inconclusive": [asdict(f) for f in inconclusive],
    }


async def _delete_snapshots(adapter: WorkloadAdapter, task_id: str, graph: GraphExport) -> int:
    """Stops every snapshot the cache still references. The test server goes
    away after the run, so for real sandboxes these would otherwise leak
    (committed container images, for example). Returns how many failed."""
    handles = {n.sandbox_id for n in graph.nodes.values() if n.sandbox_id} | set(graph.reclaimable)
    failures = 0
    for handle in sorted(handles):
        try:
            await adapter.sandbox_class(task_name=task_id, env_id=handle).stop()
        except Exception:
            failures += 1
    return failures


async def _cache_and_replay(adapter: WorkloadAdapter, args, results: List[dict]) -> int:
    status = 0
    rng = random.Random(args.seed)
    with RustServer() as server:
        for task in adapter.tasks():
            # The replay suite checks the trie these rollouts build, so they
            # run for either suite.
            rollouts = adapter.sample_rollouts(task.task_id, rng, args.rollouts)
            mismatches = await run_rollouts_vs_nocache(server.port, adapter, task.task_id, rollouts)
            graph = await export_task_graph(server.port, task.task_id, adapter, task.root_image_id)
            result: Dict[str, object] = {"task": task.task_id}
            try:
                if args.suite in ("cache", "all"):
                    print(f"cache  {task.task_id}: {'PASS' if not mismatches else f'FAIL ({len(mismatches)} mismatches)'}")
                    for m in mismatches[:10]:
                        print("   ", str(m)[:300])
                    result["cache_mismatches"] = [str(m) for m in mismatches]
                    status |= bool(mismatches)
                if args.suite in ("replay", "all"):
                    nodes = select_nodes(graph, args.max_replay_nodes, args.seed)
                    replay = await _replay(adapter, task.task_id, graph, replays=args.replays, nodes=nodes)
                    result.update(replay)
                    status |= bool(replay["bugs"])
            finally:
                failed = await _delete_snapshots(adapter, task.task_id, graph)
                if failed:
                    print(f"warning: {failed} cached snapshots of {task.task_id} could not be deleted")
                result["snapshot_delete_failures"] = failed
                results.append(result)
    return status


def _write_json(path: Optional[str], command: str, args, results: List[dict], status: int,
                inputs: Optional[dict] = None) -> None:
    if not path:
        return
    out = {"schema": "tvverify-result/v1", "command": command, "adapter": getattr(args, "adapter", None),
           "status": status, "tasks": results}
    for key in ("dump", "max_replay_nodes", "seed", "replays"):
        if hasattr(args, key):
            out[key] = getattr(args, key)
    if inputs is not None:
        out["inputs"] = inputs
        out["dump"] = inputs["dump"]
        out["adapter"] = inputs.get("adapter") or out["adapter"]
    Path(path).write_text(json.dumps(out, indent=2))


def main(args) -> int:
    adapter = load_adapter(args.adapter)
    results: List[dict] = []

    async def go() -> int:
        status = 0
        if args.suite in ("contract", "all"):
            status |= await _contract(adapter, args.seed)
            if status and args.suite == "all":
                print("skipping cache and replay suites: fix the contract failures first")
                return status
        if args.suite in ("cache", "replay", "all"):
            status |= await _cache_and_replay(adapter, args, results)
        return status

    status = asyncio.run(go())
    _write_json(args.json, "check", args, results, status)
    return status


@dataclass
class GraphInputs:
    """What check-graph verifies: the graph (a DUMP_ALL file), the snapshots
    saved with it, and the sandbox and tool-call implementations (inside an
    adapter)."""

    adapter: WorkloadAdapter
    dump: Path
    snapshots: Optional[Path]
    record: dict  # for the result JSON


def resolve_graph_inputs(args) -> GraphInputs:
    """--bundle supplies defaults; flags given on the command line win."""
    from tvverify.adapters.generic import GenericAdapter, load_class
    from tvverify.bundle import read_manifest

    bundle = read_manifest(args.bundle) if getattr(args, "bundle", None) else None

    def pick(name: str, from_bundle=None):
        value = getattr(args, name, None)
        return value if value is not None else from_bundle

    dump = pick("dump", bundle and str(bundle.dump))
    adapter_spec = pick("adapter", bundle and bundle.adapter)
    sandbox_spec = pick("sandbox", bundle and bundle.sandbox)
    tool_call_spec = pick("tool_call", bundle and bundle.tool_call)
    compare = pick("compare", bundle and bundle.compare) or "exact"
    snapshots = pick("snapshots", bundle and bundle.snapshots and str(bundle.snapshots))
    if not dump:
        raise SystemExit("check-graph needs --dump or --bundle")
    if adapter_spec:
        adapter = load_adapter(adapter_spec)
        # a sandbox or tool-call class given on its own replaces the adapter's
        if sandbox_spec:
            adapter.sandbox_class = load_class(sandbox_spec)
        if tool_call_spec:
            adapter.tool_call_class = load_class(tool_call_spec)
    elif sandbox_spec and tool_call_spec:
        adapter = GenericAdapter(load_class(sandbox_spec), load_class(tool_call_spec), comparator=compare)
    else:
        raise SystemExit("check-graph needs --adapter, or both --sandbox and --tool-call (or a --bundle naming them)")
    record = {
        "bundle": str(bundle.path) if bundle else None,
        "dump": str(dump),
        "adapter": adapter_spec,
        "sandbox": sandbox_spec or f"{adapter.sandbox_class.__module__}:{adapter.sandbox_class.__qualname__}",
        "tool_call": tool_call_spec or f"{adapter.tool_call_class.__module__}:{adapter.tool_call_class.__qualname__}",
        "compare": None if adapter_spec else compare,
        "snapshots": str(snapshots) if snapshots else None,
    }
    return GraphInputs(adapter, Path(dump), Path(snapshots) if snapshots else None, record)


async def _load_snapshots(inputs: GraphInputs, no_snapshots: bool):
    """(check snapshots?, which handles are available, why not) after loading
    the saved snapshots, when there are any."""
    from tvverify import snapshots as saved

    record = inputs.record
    if no_snapshots:
        record["snapshot_fallback_reason"] = "--no-snapshots"
        return False, None
    if inputs.snapshots is None:
        return True, None  # whatever snapshots are still live
    sandbox_class = inputs.adapter.sandbox_class
    reason = None
    if not inputs.snapshots.exists():
        reason = f"no snapshot directory {inputs.snapshots}"
    elif not saved.supports(sandbox_class):
        reason = f"{sandbox_class.__name__} has no load_snapshots(), so saved snapshots cannot be used"
    else:
        try:
            loaded = await saved.load(sandbox_class, str(inputs.snapshots))
        except Exception as error:
            reason = f"snapshots did not load: {type(error).__name__}: {str(error)[:200]}"
        else:
            record["snapshots_loaded"] = loaded.count
            record["snapshots_missing"] = loaded.missing
            if loaded.count:
                print(f"snapshots: {loaded.count} loaded from {inputs.snapshots}"
                      + (f", {len(loaded.missing)} could not be" if loaded.missing else ""))
                return True, loaded.available()
            reason = f"no snapshots loaded from {inputs.snapshots}"
    record["snapshot_fallback_reason"] = reason
    print(f"snapshots: checking outputs only ({reason})")
    return False, None


def main_graph(args) -> int:
    """check-graph: replay checks on a saved DUMP_ALL (JSON: task id -> trie)."""
    from tvverify import snapshots as saved

    inputs = resolve_graph_inputs(args)
    adapter = inputs.adapter
    if not inputs.dump.is_file():
        raise SystemExit(f"no such dump: {inputs.dump}")
    dump = json.loads(inputs.dump.read_text())
    tasks = args.task or sorted(dump)
    missing = [t for t in tasks if t not in dump]
    if missing:
        raise SystemExit(f"tasks not in the dump: {missing}")
    results: List[dict] = []

    async def go() -> int:
        status = 0
        check_snapshots, available = await _load_snapshots(inputs, args.no_snapshots)
        loaded = "snapshots_loaded" in inputs.record
        try:
            for task_id in tasks:
                graph = from_dumpall({task_id: dump[task_id]}, adapter)[task_id]
                nodes = select_nodes(graph, args.max_replay_nodes, args.seed)
                # A dump taken during a run can hold leases (not quiescent).
                result = await _replay(
                    adapter, task_id, graph, replays=args.replays, nodes=nodes,
                    check_snapshots=check_snapshots, snapshot_available=available, quiescent=False,
                )
                results.append(result)
                status |= bool(result["bugs"])
        finally:
            if loaded and not getattr(args, "keep_snapshots", False):
                try:
                    await saved.unload(adapter.sandbox_class, str(inputs.snapshots))
                except Exception as error:
                    print(f"warning: loaded snapshots were not all unloaded: {error}")
        return status

    status = asyncio.run(go())
    _write_json(args.json, "check-graph", args, results, status, inputs=inputs.record)
    return status
