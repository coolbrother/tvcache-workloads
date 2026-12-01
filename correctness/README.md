# tvverify: correctness framework for TVCache

Checks that TVCache serves what direct execution would: every value and
snapshot in a task's cache trie must match a fresh run of the same calls.

## Run it

Expects `tvclient` and `tvcache-rust` checked out next to `tvcache-workloads`:

```bash
cd tvcache-workloads/correctness
uv venv .venv && uv pip install --python .venv/bin/python pytest -e ../../tvclient -e .

.venv/bin/python -m tvverify selftest              # P1, P2, P2b below, ~10 s
.venv/bin/python -m tvverify selftest --seeds 200
.venv/bin/python -m pytest tests                   # about 50 tests; starts its own Rust servers
```

Needs `cargo`: the tests build and launch `tvcache-rust`, found at
`$TVCACHE_RUST_DIR` or in a `tvcache-rust` directory beside a parent directory.

### Unmodified or patched TVCache

tvverify runs against any `tvclient` and `tvcache-rust`: it uses whichever
`tvclient` is installed and whichever `tvcache-rust` it finds. On upstream
`main` (unmodified) it catches bugs B1, B2 and B3: the tests written for them
are marked `known_bug` and report as expected failures (`xfail`), and
`selftest` fails P1 and P2b. With the fixes (in `main` of our forks,
github.com/johnchun10) everything passes; set `TVVERIFY_PATCHED=1` to make
the `known_bug` tests required:

```bash
TVVERIFY_PATCHED=1 .venv/bin/python -m pytest tests
```

| Needs the patched repos | Why |
|---|---|
| `TraceRecorder` (`tvverify/trace`) | uses the executor's `observer=` hooks; its test is skipped otherwise |
| Several test servers at once | an unmodified server has no `--port` and always listens on 7878, so run one tvverify process at a time |

Everything else, including checking a cache trie by fresh-root replay
(`check --suite replay`), works on the unmodified code.

The bugs the `known_bug` tests catch on upstream `main`:

| Bug | Where | What goes wrong |
|---|---|---|
| B1 | `tvclient` executor | A rollout can resume from a sandbox that already contains the current call, and runs it again on its own result: the cache stores a wrong value. |
| B2 | `tvcache-rust` insert | Values are last-writer-wins but snapshots first-writer-wins, so a node's value and its snapshot can come from different runs. |
| B3 | `tvclient` executor | A failed stateful call is never inserted but stays in the sandbox history, so every deeper insert in that rollout is silently refused. |

## What is checked

| Suite | Claim | Result when it holds |
|---|---|---|
| P1 | The Rust server agrees with an independent Python model (`RefTrie`) on random protocol operations | no diffs |
| P2 | The cached executor returns exactly what a cache-free executor returns, on random rollouts, sequential and concurrent | no mismatches |
| P2b | A node's cached value and its snapshot come from the same run | no incoherent nodes, no orphaned snapshots |

Exact TVCache is only expected to match direct execution when tools are
deterministic and snapshots capture all state (the paper's assumptions A1/A2).
Tests show what happens otherwise (`test_hidden_process_state_...`).

## Layout

- `tvverify/model`: `RefTrie` (reference semantics), `GraphExport` (the trie format the validators read, built from DUMP_ALL)
- `tvverify/validators`: `structural` (C4), `offline` (C1, C2a, C3, A2 against fresh-root replay)
- `tvverify/replay`: fresh-root replay engine, the independent oracle
- `tvverify/compare`: output comparators (exact, normalized, SQL result sets, test verdicts)
- `tvverify/digest`: layered state digests
- `tvverify/trace`: records what the cache did (`TraceRecorder`, attached as `observer=` on the executor)
- `tvverify/adapters`: the workload interface (`base.WorkloadAdapter`), `generic` (an adapter from a Sandbox and a ToolCall class) and mock environments (`mock_list`, `mock_fs`)
- `tvverify/bundle.py`, `tvverify/snapshots.py`: the saved graph (`save-graph`, `check-graph --bundle`) and the saved-snapshot protocol
- `tvverify/testing`: the suites (`sandbox_contract`, `exact_vs_nocache`, `ref_vs_server`), the test server launcher and fixtures

## Bring your own sandbox and workload

A *sandbox* is the environment calls run in; a *workload* is the set of tools, tasks
and rollouts you want checked. You supply both: the sandbox as a `Sandbox`
subclass, the workload as a `WorkloadAdapter` that points at it.

1. Copy `templates/my_workload.py` and fill in the TODOs. Required: a `ToolCall`
   (`to_dict`), a `Sandbox` (`start`, `fork`, `execute`, `stop`, and either
   `equals` or `state_digest`), and a `WorkloadAdapter` (`tool_call_from_key`,
   `tasks`, and `sample_rollouts` or `scripted_paths`). Everything else has a default.
2. Check the sandbox alone (no server needed):

   ```bash
   .venv/bin/python -m tvverify check --adapter my_workload:MyAdapter --suite contract
   ```

   It checks that `equals` notices state changes, that a forked snapshot restores
   to the source's state, that restored sandboxes are independent, and that
   calls round-trip through their cache keys. Methods you have not written yet
   show up as `not implemented: ...`.
3. Run everything: `... check --adapter my_workload:MyAdapter`
   - `cache`: rollouts through the cache return what direct execution returns.
   - `replay`: every cached node matches a fresh-root replay (C1, C2a, C3).
   - `--replays N` (default 2): a mismatch is **noise** if fresh replays of the
     same call disagree with each other, otherwise it is a **BUG**. Only bugs and
     contract failures give a non-zero exit code.

4. Check a graph someone else built, such as a training run's, in a job of its
   own: see [Verify a saved graph](#verify-a-saved-graph).

`equals(other)` compares two live sandboxes (diff two filesystems, compare two
database dumps). `state_digest()` returns hashed components instead; it is
faster and says *what* differed, and the default `equals` is built on it. If
you implement neither, the snapshot state check (C2a) cannot run.

### Plugging in a workload

Subclass `tvverify.adapters.base.WorkloadAdapter` and set `sandbox_class` and
`tool_call_class`. Nothing else in the framework depends on the workload.

| Method | | What it is for |
|---|---|---|
| `tool_call_from_key(key)` | required | Rebuild a `ToolCall` from its cache key (`serialize()` output); replay uses it. |
| `tasks()` | required | The tasks to check; each gets its own cache trie. |
| `sample_rollouts(task_id, rng, count)` | required, or give `scripted_paths` | Call lists to run through the cache. Make them share prefixes. |
| `scripted_paths(task_id)` | alternative | Known-good call sequences; `sample_rollouts` draws from them. |
| `comparator_for(key)` | optional | How two outputs are judged equal. Default is exact; use a normalizing or semantic comparator (`tvverify.compare`) when outputs legitimately vary. |
| `tool_class(key)` | optional | Label for grouping results, e.g. `sql:select`. |
| `digest_policy(task_id)` / `probe_state(...)` | optional | What the state digest covers, for sandboxes that implement `state_digest`. |

`ToyFsAdapter` (`tvverify/adapters/toyfs_adapter.py`) is a complete worked example.

## Verify a saved graph

Training and verification can run apart. tvverify's inputs are the
**tool-call graph** (the cache server's DUMP_ALL, saved to a file), the
**snapshots** saved with it, a **sandbox implementation** (a `Sandbox`
class) and a **tool-call implementation** (a `ToolCall` class with
`from_dict`). Pass them one by one:

```bash
.venv/bin/python -m tvverify check-graph --dump dump.json --snapshots snapshots/ \
    --sandbox my_pkg.env:MySandbox --tool-call my_pkg.env:MyCall --json result.json
```

or save them together at the end of training and check them later:

```bash
# training job, before it ends
.venv/bin/python -m tvverify save-graph --dump dump.json --snapshots snapshots/ \
    --sandbox my_pkg.env:MySandbox --tool-call my_pkg.env:MyCall --out graph.json
# any time later, anywhere the four inputs can be imported and read
.venv/bin/python -m tvverify check-graph --bundle graph.json --json result.json
.venv/bin/python -m tvverify report results/*.json > report.md
```

Flags given with `--bundle` override what the manifest says. `--adapter`
replaces `--sandbox`/`--tool-call` with a `WorkloadAdapter`, for what the two
classes cannot say: output comparison beyond `--compare exact|normalized`,
tool-class labels, digest policy. Given both, `--sandbox`/`--tool-call`
replace the adapter's classes. `save-graph --port N` takes the dump from a
running server instead of a file.

Per task, check-graph replays `--max-replay-nodes` nodes (default 20):
merged nodes first, then the most-served half (cache hits plus resumes from
their snapshot) and a seeded random sample of the rest. A replay that cannot
run (`Failed to execute`, or an exception) is **inconclusive**: reported, but
no exit code.

### The saved graph (`graph.json`, schema `tvverify-graph/v1`)

```json
{
  "schema": "tvverify-graph/v1",
  "dump": "dumps/dump_007.json",
  "dump_shape": "contracted",
  "snapshots": "snapshots",
  "sandbox": "tvcache_workloads.bash.verify:ManagerSandbox",
  "tool_call": "tvcache_workloads.bash.tool_call:BashToolCall",
  "adapter": "tvcache_workloads.bash.verify:TerminalBenchAdapter",
  "compare": "exact",
  "tasks": {"<task id>": {"number_of_nodes": 120, "number_of_sandboxes": 14}},
  "created": "2026-11-23T18:00:00Z",
  "producer": "train_pilot.sh <run>",
  "snapshots_saved": {"snapshots": 14, "images": 20, "bytes": 1234567, "seconds": 41.0}
}
```

- Paths are relative to the manifest, and nothing is copied: the dump and the
  snapshot directory stay where training wrote them, and the run folder can be
  moved as a whole.
- `snapshots` belongs to exactly this dump. An earlier dump refers to snapshots
  that were evicted since, so check it with `--no-snapshots`.
- `snapshots` is `null` when they could not be saved (`snapshots_error` says
  why); check-graph then checks outputs only.
- `dump_shape` is informational. The reader tells the two shapes apart itself.

**The dump** is the server's DUMP_ALL, verbatim: a JSON object from task id to
trie. A server without graph contraction writes each node as
`{"children": {<call>: <node>}, "value", "runtime", "sandbox_id",
"number_of_cache_hits", "number_of_lpm_hits"}`. A server with contraction
writes `{"children": [<node>], "tool_calls": {<call>: {"value", "runtime",
"embedding"}}, "settled", "sandbox_id", ...}`, because a merged node holds
several calls. Each task also carries `number_of_nodes`,
`number_of_sandboxes`, `size_in_bytes`, `sandbox_references` and
`reclaimable_sandboxes`. A `<call>` is the cache key, `ToolCall.serialize()`.
`tvverify/model/dump.py` reads both shapes: each extra call on a merged node
becomes an *alias* of the node, with its own value and runtime and the node's
snapshot, so replaying an alias checks the merge itself.

### Saved snapshots: an optional protocol on your Sandbox class

Snapshots usually die with the job that took them (container images in that
node's store). To check them later, the sandbox class implements three
classmethods (`tvverify/snapshots.py`):

| Classmethod | Called by | Does |
|---|---|---|
| `save_snapshots(directory) -> dict` | `save-graph --snapshots` | write every snapshot to `directory`; return counts for the log |
| `load_snapshots(directory) -> {"snapshots", "missing", "handles"}` | `check-graph`, before replaying | make the saved snapshots restorable here. `missing` and `handles` (optional: exactly the loaded ones) are written as the dump's `sandbox_id` holds them |
| `unload_snapshots(directory)` | `check-graph`, afterwards (unless `--keep-snapshots`) | delete what was loaded; the directory keeps it |

A snapshot that did not load is skipped by the snapshot check (C2a), and isn't
reported as a bug. If the directory is gone, the sandbox has no
`load_snapshots`, or nothing loads, check-graph checks outputs only and says
why in the result JSON (`inputs.snapshot_fallback_reason`) and in the report.
`TerminalBenchSandbox` implements the protocol on the container manager's
`/save_snapshots` and `/load_snapshots`, and `ToyFsSandbox` on a JSON file.
