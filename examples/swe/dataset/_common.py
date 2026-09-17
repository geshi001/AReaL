"""Shared normalized-record helpers for SWE example datasets."""

from __future__ import annotations

import shlex
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any


def nested_instance(item: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of ``extra_info.instance`` when present."""
    extra_info = item.get("extra_info")
    if not isinstance(extra_info, dict):
        return {}
    instance = extra_info.get("instance")
    return dict(instance) if isinstance(instance, dict) else {}


def prompt_text(item: dict[str, Any]) -> str:
    """Extract the task prompt from supported flat or chat-style fields."""
    problem = item.get("problem_statement") or item.get("raw_prompt")
    if isinstance(problem, str) and problem.strip():
        return problem
    prompt = item.get("prompt")
    if isinstance(prompt, str):
        return prompt
    if isinstance(prompt, list):
        contents = [
            str(message.get("content") or "")
            for message in prompt
            if isinstance(message, dict) and message.get("role") == "user"
        ]
        return "\n".join(content for content in contents if content)
    return ""


def command_body(value: Any) -> str:
    """Normalize setup commands to one shell-script body."""
    if not value:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "\n".join(str(command) for command in value if command)
    raise TypeError(f"Expected setup commands as a string or list, got {type(value)}")


def remove_future_commits_script(workdir: str) -> str:
    """Return verl's Git-ref cleanup used before an agent sees a repository."""
    return f"""\
cd {shlex.quote(workdir)}
current_branch=$(git rev-parse --abbrev-ref HEAD)
git for-each-ref --format='%(refname)' | while read -r ref; do
    if [[ "$ref" == refs/heads/* ]]; then
        branch_name="${{ref#refs/heads/}}"
        if [[ "$branch_name" != "$current_branch" ]]; then
            git branch -f "$branch_name" HEAD
        fi
    else
        git update-ref "$ref" HEAD 2>/dev/null || true
    fi
done
git stash clear 2>/dev/null || true
git reflog expire --expire=now --all 2>/dev/null || true
git gc --prune=now 2>/dev/null || true
""".strip()


def repository_setup_script(
    workdir: str,
    *,
    base_commit: Any = "",
    reset: bool = False,
    setup_commands: Any = "",
) -> str:
    """Compose adapter preparation in the same order as verl UnifiedEvaluator."""
    lines = [f"cd {shlex.quote(workdir)}"]
    if reset:
        lines.append("git reset --hard HEAD")
    if base_commit:
        lines.append(f"git checkout {shlex.quote(str(base_commit))}")
    setup_body = command_body(setup_commands).strip().removesuffix("\\n")
    if setup_body:
        lines.append(setup_body)
    lines.append(remove_future_commits_script(workdir))
    return "\n".join(lines)


def canonical_record(
    *,
    dataset_id: str,
    data_source: str,
    instance_id: Any,
    problem_statement: Any,
    image: Any,
    workdir: Any,
    eval_script: Any,
    eval_setup_script: Any = "",
    gold_patch: Any = "",
    repo: Any = "",
    base_commit: Any = "",
    pre_commands: Any = "",
    root_pre_commands: Any = "",
    patch_exclude_paths: Iterable[str] = (),
) -> dict[str, Any]:
    """Return the single task protocol consumed by AReaL-SWEAgent."""
    record = {
        "dataset_id": dataset_id,
        "data_source": str(data_source or dataset_id),
        "instance_id": str(instance_id or "").strip(),
        "problem_statement": str(problem_statement or "").strip(),
        "image": str(image or "").strip(),
        "workdir": str(workdir or "/testbed").strip(),
        "eval_script": str(eval_script or ""),
        "eval_setup_script": str(eval_setup_script or ""),
        "pre_commands": command_body(pre_commands),
        "root_pre_commands": command_body(root_pre_commands),
        "patch_exclude_paths": [str(path) for path in patch_exclude_paths],
        "gold_patch": str(gold_patch or ""),
        "repo": str(repo or ""),
        "base_commit": str(base_commit or ""),
    }
    missing = [
        key
        for key in ("instance_id", "problem_statement", "image", "eval_script")
        if not record[key]
    ]
    if missing:
        raise ValueError(
            f"{dataset_id} row {record['instance_id'] or '<unknown>'} is missing "
            f"required normalized fields: {', '.join(missing)}"
        )
    return record


@dataclass(frozen=True)
class NormalizedRecord:
    """A canonical task record plus normalization diagnostics."""

    record: dict[str, Any]
    generated_eval_script: bool = False
    nested_instance: bool = False
    rewritten_image: bool = False
