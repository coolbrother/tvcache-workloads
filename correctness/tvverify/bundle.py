"""The saved tool-call graph (`tvverify-graph/v1`) and `tvverify save-graph`.

A training job saves what verification needs and ends; tvverify checks it
later, anywhere, with `check-graph --bundle graph.json`. The manifest names
the four inputs and refers to the large files by path (relative to the
manifest), so nothing is copied:

    {
      "schema": "tvverify-graph/v1",
      "dump": "dumps/dump_007.json",     # the server's DUMP_ALL, verbatim
      "dump_shape": "contracted",         # or "plain"; informational
      "snapshots": "snapshots",           # what sandbox.save_snapshots wrote, or null
      "sandbox": "pkg.mod:SandboxClass",
      "tool_call": "pkg.mod:ToolCallClass",
      "adapter": "pkg.mod:Adapter",       # optional (comparators, tool classes, digest policy)
      "compare": "exact",                 # without an adapter: exact or normalized
      "tasks": {"<task id>": {"number_of_nodes": 12, "number_of_sandboxes": 4}},
      "created": "...", "producer": "..."
    }

The snapshots, when present, are those of exactly this dump: a dump taken
earlier refers to snapshots that may since have been evicted.

    python -m tvverify save-graph --dump dump.json --snapshots snapshots/ \\
        --sandbox pkg.mod:MySandbox --tool-call pkg.mod:MyCall --out graph.json
"""

import asyncio
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from tvverify.model.dump import is_contracted

SCHEMA = "tvverify-graph/v1"


@dataclass
class Bundle:
    """A manifest with its paths resolved."""

    path: Path
    dump: Path
    snapshots: Optional[Path]
    sandbox: Optional[str]
    tool_call: Optional[str]
    adapter: Optional[str]
    compare: str
    data: dict


def _relative(target: Path, base: Path) -> str:
    try:
        return os.path.relpath(target.resolve(), base.resolve())
    except ValueError:  # another drive on Windows
        return str(target.resolve())


def describe_dump(dump: dict) -> dict:
    shapes = {"contracted" if is_contracted(t) else "plain" for t in dump.values()}
    tasks = {
        task_id: {k: t[k] for k in ("number_of_nodes", "number_of_sandboxes") if k in t}
        for task_id, t in sorted(dump.items())
    }
    return {"dump_shape": shapes.pop() if len(shapes) == 1 else ("mixed" if shapes else "plain"), "tasks": tasks}


def write_manifest(
    out: Path,
    *,
    dump: Path,
    sandbox: str,
    tool_call: str,
    snapshots: Optional[Path] = None,
    adapter: Optional[str] = None,
    compare: str = "exact",
    producer: str = "",
    extra: Optional[dict] = None,
) -> dict:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    base = out.parent
    manifest = {
        "schema": SCHEMA,
        "dump": _relative(Path(dump), base),
        **describe_dump(json.loads(Path(dump).read_text())),
        "snapshots": _relative(Path(snapshots), base) if snapshots else None,
        "sandbox": sandbox,
        "tool_call": tool_call,
        "adapter": adapter,
        "compare": compare,
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "producer": producer,
        **(extra or {}),
    }
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(json.dumps(manifest, indent=2) + "\n")
    tmp.rename(out)
    return manifest


def read_manifest(path: str) -> Bundle:
    path = Path(path)
    if path.is_dir():
        path = path / "graph.json"
    data = json.loads(path.read_text())
    if data.get("schema") != SCHEMA:
        raise SystemExit(f"{path}: schema {data.get('schema')!r}, expected {SCHEMA!r}")
    base = path.parent

    def resolve(value: Optional[str]) -> Optional[Path]:
        return None if not value else (base / value)

    return Bundle(
        path=path,
        dump=resolve(data["dump"]),
        snapshots=resolve(data.get("snapshots")),
        sandbox=data.get("sandbox"),
        tool_call=data.get("tool_call"),
        adapter=data.get("adapter"),
        compare=data.get("compare") or "exact",
        data=data,
    )


async def _dump_live(host: str, port: int) -> dict:
    from tvclient import TVCacheClient

    async with TVCacheClient(host, port, timeout=120) as client:
        return await client.dump_all()


def main_save(args) -> int:
    """save-graph: write the manifest, and the dump and snapshots it needs."""
    from tvverify import snapshots as saved
    from tvverify.adapters.generic import load_class

    out = Path(args.out)
    sandbox_class = load_class(args.sandbox)
    load_class(args.tool_call)  # fail now, not in the verification job
    if args.dump:
        dump_path = Path(args.dump)
        if not dump_path.is_file():
            raise SystemExit(f"no such dump: {dump_path}")
    else:
        dump_path = out.parent / "dump.json"
        dump_path.parent.mkdir(parents=True, exist_ok=True)
        dump_path.write_text(json.dumps(asyncio.run(_dump_live(args.host, args.port))))
    extra = {}
    snapshots_dir = None
    if args.snapshots:
        started = time.time()
        try:
            result = asyncio.run(saved.save(sandbox_class, args.snapshots))
            snapshots_dir = Path(args.snapshots)
            extra["snapshots_saved"] = {**result, "seconds": round(time.time() - started, 1)}
            size = f", {result['bytes'] / 2**30:.1f} GB" if isinstance(result.get("bytes"), (int, float)) else ""
            print(f"save-graph: {result.get('snapshots', '?')} snapshots saved to {args.snapshots}{size} "
                  f"in {time.time() - started:.0f} s")
        except Exception as error:  # the graph is still worth checking without them
            extra["snapshots_error"] = f"{type(error).__name__}: {str(error)[:300]}"
            print(f"save-graph: snapshots not saved, so check-graph will check outputs only: {extra['snapshots_error']}")
    manifest = write_manifest(
        out, dump=dump_path, sandbox=args.sandbox, tool_call=args.tool_call, snapshots=snapshots_dir,
        adapter=args.adapter, compare=args.compare, producer=args.producer, extra=extra,
    )
    nodes = sum(t.get("number_of_nodes", 0) for t in manifest["tasks"].values())
    print(f"save-graph: {out}: {len(manifest['tasks'])} tasks, {nodes} nodes, "
          f"snapshots {'at ' + manifest['snapshots'] if manifest['snapshots'] else 'none'}")
    return 0
