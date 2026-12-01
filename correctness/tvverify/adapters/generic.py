"""A WorkloadAdapter built from just a Sandbox class and a ToolCall class.

check-graph needs no workload-specific code beyond those two: calls are
rebuilt from their cache keys with ToolCall.from_dict (the inverse of
to_dict, so `json.loads(key)` is its input), and the tasks come from the
dump. Write a WorkloadAdapter only for what this one cannot guess: how two
outputs are judged equal beyond `exact` / `normalized`, tool-class labels,
or a digest policy.
"""

import importlib
import json
from typing import Optional, Sequence

from tvclient.tool_call import TestToolCall, ToolCall

from tvverify.adapters.base import TaskSpec, WorkloadAdapter
from tvverify.compare.base import Comparator, ExactComparator
from tvverify.compare.normalizers import NormalizedComparator

COMPARATORS = ("exact", "normalized")


def load_class(spec: str):
    """`package.module:Name` (or `package.module:Name.attr`) -> that object."""
    module_name, _, attr = spec.partition(":")
    if not module_name or not attr:
        raise SystemExit(f"expected package.module:Name, got {spec!r}")
    target = importlib.import_module(module_name)
    for part in attr.split("."):
        target = getattr(target, part)
    return target


class GenericAdapter(WorkloadAdapter):
    name = "generic"

    def __init__(self, sandbox_class: type, tool_call_class: type, comparator: str = "exact",
                 tasks: Optional[Sequence[TaskSpec]] = None):
        if comparator not in COMPARATORS:
            raise ValueError(f"comparator must be one of {COMPARATORS}, got {comparator!r}")
        self.sandbox_class = sandbox_class
        self.tool_call_class = tool_call_class
        self.comparator = comparator
        self._tasks = list(tasks or [])

    def tool_call_from_key(self, key: str) -> ToolCall:
        if self.is_test_key(key):
            return TestToolCall("")
        return self.tool_call_class.from_dict(json.loads(key))

    def tasks(self) -> Sequence[TaskSpec]:
        return self._tasks

    def comparator_for(self, key: str) -> Comparator:
        # a test result is the reward and must match exactly
        if self.comparator == "normalized" and not self.is_test_key(key):
            return NormalizedComparator()
        return ExactComparator()
