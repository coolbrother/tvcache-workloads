"""Builds the veRL training parquet from Terminal-Bench task directories.

    python -m tvcache_workloads.bash.verl.dataset \\
        ../container-manager-public/tasks_easy_network_skip train.parquet
    # several task directories, a chosen subset:
    python -m tvcache_workloads.bash.verl.dataset tasks_easy tasks_medium train.parquet \\
        --include fix-permissions sqlite-with-gcov

One row per task: the system prompt plus the task's instruction (task.yaml),
the task id in extra_info (and as the bash tool's create_kwargs), and no
ground truth: the reward comes from running the task's tests.
"""

import argparse
import re
from pathlib import Path
from typing import List, Optional

import yaml

DATA_SOURCE = "terminal_bench"
TOOL_NAME = "bash"
SYSTEM_PROMPT = (
    "You are an agent working in a Linux terminal inside a container. Complete the user's task "
    "by calling the `bash` tool, one shell command per call; each call returns the command's "
    "terminal output. Files, the working directory and exported variables persist between calls. "
    "When the task is done, reply without calling a tool; the task's tests then run on the final state."
)


# The container manager writes each snapshot and restore as a copy of the task
# directory, `<task>_<uuid4>`, next to the real ones, and removes it only when
# the snapshot is deleted. A run cut off by its time limit leaves them behind,
# so they must never be read as tasks.
SNAPSHOT_DIR = re.compile(r"_[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")


def task_rows(
    tasks_dir: Path, exclude: frozenset = frozenset(), include: Optional[frozenset] = None
) -> List[dict]:
    rows = []
    for task_yaml in sorted(Path(tasks_dir).glob("*/task.yaml")):
        task = task_yaml.parent.name
        if task in exclude or SNAPSHOT_DIR.search(task):
            continue
        if include is not None and task not in include:
            continue
        instruction = yaml.safe_load(task_yaml.read_text())["instruction"].strip()
        rows.append({
            "data_source": DATA_SOURCE,
            "prompt": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": instruction},
            ],
            "ability": "terminal",
            "reward_model": {"style": "rule", "ground_truth": ""},
            "extra_info": {
                "task_id": task,
                "need_tools_kwargs": True,
                "tools_kwargs": {TOOL_NAME: {"create_kwargs": {"task_id": task}}},
            },
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("paths", type=Path, nargs="+", help="task directories..., then the output parquet")
    parser.add_argument("--exclude", nargs="*", default=[], help="task names to leave out")
    parser.add_argument("--include", nargs="*", default=None, help="only these task names")
    args = parser.parse_args()
    if len(args.paths) < 2:
        parser.error("give at least one task directory and the output path")
    *task_dirs, output = args.paths
    include = frozenset(args.include) if args.include else None
    rows, seen = [], set()
    for tasks_dir in task_dirs:
        for row in task_rows(tasks_dir, frozenset(args.exclude), include):
            task = row["extra_info"]["task_id"]
            if task not in seen:  # the first directory listing a task wins
                seen.add(task)
                rows.append(row)
    if not rows:
        raise SystemExit(f"no */task.yaml under {', '.join(map(str, task_dirs))}")
    if include is not None and seen != include:
        raise SystemExit(f"tasks not found: {sorted(include - seen)}")
    args.output = output
    import pandas as pd  # in veRL's environment

    pd.DataFrame(rows).to_parquet(args.output)
    print(f"wrote {len(rows)} tasks to {args.output}")


if __name__ == "__main__":
    main()
