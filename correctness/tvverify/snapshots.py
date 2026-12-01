"""Saved snapshots: an optional protocol a Sandbox class can implement.

A training run's snapshots usually die with it (container images in the
node's image store, records in the manager's memory). To check them later,
in a job of its own, the sandbox class writes them to a directory and loads
them back. tvverify asks for three classmethods, all optional:

    @classmethod
    async def save_snapshots(cls, directory: str) -> dict
        Writes every snapshot the sandbox backend holds to `directory`.
        Returns counts for the log, e.g. {"snapshots": 9, "bytes": ...}.

    @classmethod
    async def load_snapshots(cls, directory: str) -> dict
        Makes what save_snapshots wrote restorable again here, i.e.
        cls(task_name=..., env_id=handle).start() works for its handles.
        Returns {"snapshots": <int loaded>,
                 "missing": [handle, ...],   # saved but could not be loaded
                 "handles": [handle, ...]}   # optional: exactly the loaded ones
        Handles are written as they appear in the dump's `sandbox_id`.

    @classmethod
    async def unload_snapshots(cls, directory: str) -> None
        Deletes what load_snapshots loaded; the directory keeps them.

A sandbox without them still works: the snapshot check (C2a) then runs only
on snapshots that are still live, or is skipped with --no-snapshots.
"""

from dataclasses import dataclass, field
from typing import Callable, List, Optional, Set


class SnapshotsUnsupported(Exception):
    """The sandbox class has no hook for saved snapshots."""


def supports(sandbox_class: type, hook: str = "load_snapshots") -> bool:
    return callable(getattr(sandbox_class, hook, None))


def _hook(sandbox_class: type, hook: str):
    method = getattr(sandbox_class, hook, None)
    if not callable(method):
        raise SnapshotsUnsupported(
            f"{sandbox_class.__name__} has no {hook}() classmethod, so it cannot use saved snapshots "
            "(see tvverify/snapshots.py)"
        )
    return method


@dataclass
class LoadedSnapshots:
    count: int
    missing: List[str] = field(default_factory=list)
    handles: Optional[Set[str]] = None  # None: the sandbox did not say which

    def available(self) -> Callable[[str], bool]:
        """Whether a dump's snapshot handle can be restored now."""
        missing = set(self.missing)
        if self.handles is not None:
            handles = set(self.handles)
            return lambda handle: handle in handles
        return lambda handle: handle not in missing


async def save(sandbox_class: type, directory: str) -> dict:
    return dict(await _hook(sandbox_class, "save_snapshots")(str(directory)) or {})


async def load(sandbox_class: type, directory: str) -> LoadedSnapshots:
    result = await _hook(sandbox_class, "load_snapshots")(str(directory)) or {}
    handles = result.get("handles")
    return LoadedSnapshots(
        count=int(result.get("snapshots", 0)),
        missing=list(result.get("missing", [])),
        handles=set(handles) if handles is not None else None,
    )


async def unload(sandbox_class: type, directory: str) -> None:
    if supports(sandbox_class, "unload_snapshots"):
        await _hook(sandbox_class, "unload_snapshots")(str(directory))
