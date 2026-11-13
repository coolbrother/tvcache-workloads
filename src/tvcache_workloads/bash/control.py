"""The training run's control channel to the server node.

One process on the server node (bash/scripts/perlmutter/cache_sidecar.py)
owns the fork bank and the contractor. The trainer tells it where each step
begins and ends, and rollout workers ask it for ready-made sandboxes. Requests
are one JSON line per connection, answered by one JSON line.

    {"op": "take", "task": "<cache task id>", "parent": "<snapshot id or root>"}
    -> {"env_id": "<live id>" | null}

Ops (served by cache_sidecar.py): take, warm, begin, end, stats.
"""

import asyncio
import json
import os
import socket
from typing import ClassVar, Optional, Tuple

from tvclient import AbstractForkGenerator

from tvcache_workloads.bash.verify import VerifiableSandbox

CONTROL_PORT_ENV = "TVCACHE_CONTROL_PORT"
# Roots whose contents decide whether two contraction sandboxes are equal.
# /app alone (the tvverify default) would call `pip install pandas==1.4` and
# `pip install pandas==2.0` equal; these cover where tasks install and write.
EQUALS_ROOTS_ENV = "TVCACHE_EQUALS_ROOTS"
DEFAULT_EQUALS_ROOTS = ("/app", "/usr", "/etc", "/opt", "/root", "/home", "/srv", "/var/lib", "/tmp")


def control_address() -> Optional[Tuple[str, int]]:
    port = os.environ.get(CONTROL_PORT_ENV)
    if not port:
        return None
    return os.environ.get("TVCACHE_HOST", "127.0.0.1"), int(port)


def call(op: str, timeout: float = 3600.0, **fields) -> dict:
    """Blocking request (the trainer's hooks are synchronous)."""
    address = control_address()
    if address is None:
        return {}
    with socket.create_connection(address, timeout=timeout) as sock:
        sock.sendall((json.dumps({"op": op, **fields}) + "\n").encode())
        reply = sock.makefile("r").readline()
    return json.loads(reply) if reply else {}


async def acall(op: str, timeout: float = 60.0, **fields) -> dict:
    address = control_address()
    if address is None:
        return {}
    reader, writer = await asyncio.wait_for(asyncio.open_connection(*address), timeout)
    try:
        writer.write((json.dumps({"op": op, **fields}) + "\n").encode())
        await writer.drain()
        reply = await asyncio.wait_for(reader.readline(), timeout)
    finally:
        writer.close()
    return json.loads(reply) if reply else {}


class RemoteForkGenerator(AbstractForkGenerator):
    """The executor's fork bank, living in the sidecar process (one shelf for
    every rollout worker)."""

    async def get_forked_env(self, task_name: str, parent_env_id: str) -> Optional[str]:
        return (await acall("take", task=task_name, parent=parent_env_id)).get("env_id")


class ContractionSandbox(VerifiableSandbox):
    """What the contractor builds and compares: equal means the same files under
    the equals roots, the same cwd and the same exported variables.

    Ignored: files that differ between two runs of the same command without
    changing what a later command sees. Byte-compiled .pyc files carry build
    timestamps, pip's HTTP cache has per-download entries, and each container
    has its own hostname/hosts. (Two identical `pip install pandas==2.0.0`
    runs differ in exactly these.)"""

    ignore_paths: ClassVar[Tuple[str, ...]] = (
        "*/__pycache__/*", "*.pyc", "/root/.cache/*", "/etc/hostname", "/etc/hosts", "/etc/resolv.conf",
    )

    watch_roots: ClassVar[Tuple[str, ...]] = tuple(
        os.environ.get(EQUALS_ROOTS_ENV, " ".join(DEFAULT_EQUALS_ROOTS)).split()
    )
