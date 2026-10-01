"""SWE-bench normalization and self-contained evaluation scripts."""

from __future__ import annotations

import base64
import json
import os
import re
import shlex
import zlib
from typing import Any

from examples.swe.dataset._common import (
    NormalizedRecord,
    canonical_record,
    nested_instance,
    prompt_text,
    repository_setup_script,
)

_IMAGE_REGISTRY = os.getenv(
    "SWE_BENCH_IMAGE_REGISTRY",
    "kweecr01-w0mvk3.swr.cn-southwest-204-dev.myhuaweicloud.com/"
    "swebench_verified/swebench",
).rstrip("/")
_IMAGE_ARCH = os.getenv("SWE_BENCH_IMAGE_ARCH", "x86_64")
_IMAGE_TAG = os.getenv("SWE_BENCH_IMAGE_TAG", "latest")
_DIFF_GIT_RE = re.compile(r"^diff --git a/(.+?) b/(.+?)\s*$", re.MULTILINE)
_REPO_TEST_COMMANDS = {
    "astropy/astropy": "pytest -rA",
    "django/django": (
        "./tests/runtests.py --verbosity 2 --settings=test_sqlite --parallel 1"
    ),
    "sympy/sympy": (
        "PYTHONWARNINGS='ignore::UserWarning,ignore::SyntaxWarning' "
        "bin/test -C --verbose"
    ),
}

_EVAL_SETUP_SCRIPT = r"""#!/usr/bin/env bash
set -euo pipefail
python - <<'PY_AWEAGENT_SWEBENCH_SETUP'
import base64
import json
import pathlib
import subprocess
import sys
import zlib

payload = json.loads(
    zlib.decompress(
        base64.b64decode("__SWEBENCH_SETUP_PAYLOAD__")
    ).decode("utf-8")
)


def run(command, *, check=True):
    result = subprocess.run(
        command,
        universal_newlines=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if result.stdout:
        print(result.stdout, end="")
    if result.stderr:
        print(result.stderr, end="", file=sys.stderr)
    if check and result.returncode != 0:
        raise SystemExit(result.returncode)
    return result


# The model patch is untrusted. Reset tracked tests as root before applying the
# trusted SWE-bench test patch, and keep those files root-controlled for the
# subsequent root evaluator process.
tracked = run(
    [
        "git",
        "-c",
        "core.quotePath=false",
        "ls-files",
        "-z",
        "tests/",
        "test/",
        "Test/",
        "Tests/",
        "**/test_*.py",
        "**/*_test.py",
        "**/conftest.py",
    ],
    check=False,
).stdout.split("\0")
tracked = [path for path in tracked if path]
for offset in range(0, len(tracked), 200):
    run(["git", "checkout", "HEAD", "--", *tracked[offset : offset + 200]])

base_commit = payload["base_commit"] or "HEAD"
modified_files = payload["modified_files"]
for offset in range(0, len(modified_files), 200):
    run(
        [
            "git",
            "checkout",
            base_commit,
            "--",
            *modified_files[offset : offset + 200],
        ]
    )
new_files = payload["new_files"]
for offset in range(0, len(new_files), 200):
    run(["rm", "-f", "--", *new_files[offset : offset + 200]])

test_patch = payload["test_patch"]
if not test_patch:
    print("SWE-bench row has no test_patch", file=sys.stderr)
    raise SystemExit(1)

patch_path = pathlib.Path("/tmp/aweagent-swebench-test.patch")
patch_path.write_text(test_patch, encoding="utf-8")
apply_attempts = [
    ["git", "apply", "-v", "--whitespace=nowarn", str(patch_path)],
    ["git", "apply", "-v", "--3way", "--whitespace=nowarn", str(patch_path)],
]
for command in apply_attempts:
    result = run(command, check=False)
    if result.returncode == 0:
        break
else:
    # Some prepared images may already contain the official test patch.
    already_applied = run(
        ["git", "apply", "--reverse", "--check", str(patch_path)],
        check=False,
    )
    if already_applied.returncode != 0:
        print("SWE-bench test_patch failed to apply", file=sys.stderr)
        raise SystemExit(1)
PY_AWEAGENT_SWEBENCH_SETUP
"""

_EVAL_SCRIPT = r"""#!/usr/bin/env bash
set -euo pipefail
if [[ -f /opt/miniconda3/bin/activate ]]; then
    source /opt/miniconda3/bin/activate
    conda activate testbed
fi
python - <<'PY_AWEAGENT_SWEBENCH'
import base64
import json
import subprocess
import sys
import zlib

payload = json.loads(
    zlib.decompress(base64.b64decode("__SWEBENCH_PAYLOAD__")).decode("utf-8")
)


def run(command, *, check=True, shell=False):
    kwargs = {"shell": shell, "universal_newlines": True}
    if shell:
        kwargs["executable"] = "/bin/bash"
    else:
        kwargs["stdout"] = subprocess.PIPE
        kwargs["stderr"] = subprocess.PIPE
    result = subprocess.run(command, **kwargs)
    if not shell:
        if result.stdout:
            print(result.stdout, end="")
        if result.stderr:
            print(result.stderr, end="", file=sys.stderr)
    if check and result.returncode != 0:
        raise SystemExit(result.returncode)
    return result


install_command = payload["install_command"]
if install_command:
    print(f"+ {install_command}", flush=True)
    run(install_command, shell=True)

test_commands = payload["test_commands"]
if not test_commands:
    print("SWE-bench row has no test_cmd", file=sys.stderr)
    raise SystemExit(1)

for command in test_commands:
    print(f"+ {command}", flush=True)
    run(command, shell=True)
PY_AWEAGENT_SWEBENCH
"""


def _build_image(instance_id: Any) -> str:
    """Build verl's mirrored SWE-bench image name when none is provided."""
    suffix = str(instance_id or "").lower().replace("__", "_1776_")
    return f"{_IMAGE_REGISTRY}/sweb.eval.{_IMAGE_ARCH}.{suffix}:{_IMAGE_TAG}"


def _split_patch_files(patch: str) -> tuple[list[str], list[str]]:
    """Return modified and new paths using verl's test-patch classification."""
    modified: list[str] = []
    new: list[str] = []
    if not patch:
        return modified, new

    sections = re.split(r"(?=^diff --git )", patch, flags=re.MULTILINE)
    for section in sections:
        if not section.strip():
            continue
        header = _DIFF_GIT_RE.search(section)
        if not header:
            continue
        b_path = header.group(2)
        minus_match = re.search(r"^--- (.+?)\s*$", section, flags=re.MULTILINE)
        minus = minus_match.group(1) if minus_match else ""
        (new if minus == "/dev/null" else modified).append(b_path)
    return modified, new


def _parse_test_commands(raw: Any) -> list[str]:
    if not raw:
        return []
    if isinstance(raw, str):
        command = raw.strip()
        return [command] if command else []
    if isinstance(raw, list):
        return [str(command).strip() for command in raw if str(command).strip()]
    raise TypeError(f"Expected test_cmd as a string or list, got {type(raw)}")


def _is_test_cmd_row(item: dict[str, Any]) -> bool:
    has_fail_to_pass = "fail_to_pass" in item or "FAIL_TO_PASS" in item
    has_pass_to_pass = "pass_to_pass" in item or "PASS_TO_PASS" in item
    return (
        bool(item.get("test_patch"))
        and bool(item.get("test_cmd"))
        and has_fail_to_pass
        and has_pass_to_pass
    )


def _swebench_ma_task(item: dict[str, Any]) -> dict[str, Any]:
    extra_info = item.get("extra_info")
    if not isinstance(extra_info, dict):
        return {}
    tools_kwargs = extra_info.get("tools_kwargs")
    if not isinstance(tools_kwargs, dict):
        return {}
    task = tools_kwargs.get("task")
    if not isinstance(task, dict) or task.get("name") != "swe_bench":
        return {}
    return task


def _parse_test_selectors(raw: Any, field_name: str) -> list[str]:
    selectors = json.loads(raw) if isinstance(raw, str) else raw
    if not isinstance(selectors, list):
        raise TypeError(f"Expected {field_name} as a JSON list or list")
    return [str(selector) for selector in selectors if str(selector)]


def _test_patch_directives(repo: str, test_patch: str) -> list[str]:
    modified, new = _split_patch_files(test_patch)
    directives = list(dict.fromkeys([*modified, *new]))
    if repo == "django/django":
        directives = [
            path.removesuffix(".py").removeprefix("tests/").replace("/", ".")
            for path in directives
        ]
    return directives


def _promote_swebench_ma_task(item: dict[str, Any]) -> bool:
    """Promote the ModelArts nested SWE-bench task into grading fields."""
    task = _swebench_ma_task(item)
    metadata = task.get("metadata") if task else None
    if not isinstance(metadata, dict):
        return False

    repo = str(metadata.get("repo") or "")
    test_command = _REPO_TEST_COMMANDS.get(repo)
    if not test_command:
        raise ValueError(f"Unsupported SWE-bench MA repository: {repo or '<missing>'}")
    test_patch = str(metadata.get("test_patch") or "")
    if repo == "astropy/astropy":
        directives = list(
            dict.fromkeys(
                _parse_test_selectors(metadata.get("FAIL_TO_PASS"), "FAIL_TO_PASS")
                + _parse_test_selectors(metadata.get("PASS_TO_PASS"), "PASS_TO_PASS")
            )
        )
    else:
        directives = _test_patch_directives(repo, test_patch)
    if not directives:
        raise ValueError("SWE-bench MA row has no test directives")

    instance_id = metadata.get("instance_id")
    promoted = {
        "instance_id": instance_id,
        "problem_statement": metadata.get("problem_statement"),
        "repo": repo,
        "base_commit": metadata.get("base_commit"),
        "patch": metadata.get("patch"),
        "test_patch": test_patch,
        "FAIL_TO_PASS": metadata.get("FAIL_TO_PASS"),
        "PASS_TO_PASS": metadata.get("PASS_TO_PASS"),
        "test_cmd": f"{test_command} {shlex.join(directives)}",
        "image": _build_image(instance_id),
        "workdir": "/testbed",
    }
    for key, value in promoted.items():
        if item.get(key) is None:
            item[key] = value
    return True


def _promote_nested_instance(item: dict[str, Any]) -> bool:
    """Promote task fields from ``extra_info.instance`` when present."""
    extra_info = item.get("extra_info")
    if not isinstance(extra_info, dict):
        return False

    instance = extra_info.get("instance")
    if not isinstance(instance, dict):
        return False

    for key, value in instance.items():
        if key == "extra_info":
            continue
        if item.get(key) is None:
            item[key] = value

    if not item.get("image") and extra_info.get("image"):
        item["image"] = extra_info["image"]
    if not item.get("workdir") and extra_info.get("workdir"):
        item["workdir"] = extra_info["workdir"]
    return True


def build_swebench_test_cmd_eval_script(item: dict[str, Any]) -> str:
    """Build a binary-reward script from prepared SWE-bench grading fields."""
    payload = {
        "test_patch": str(item.get("test_patch") or ""),
        "test_commands": _parse_test_commands(item.get("test_cmd")),
        # verl's current SweBenchAdapter defaults rerun_install=False. Preserve
        # an explicitly prepared command without injecting one from repo name.
        "install_command": str(item.get("install_command") or ""),
    }
    encoded = base64.b64encode(
        zlib.compress(
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode(
                "utf-8"
            )
        )
    ).decode("ascii")
    return _EVAL_SCRIPT.replace("__SWEBENCH_PAYLOAD__", encoded)


def build_swebench_test_cmd_eval_setup_script(item: dict[str, Any]) -> str:
    """Build the trusted root setup for a prepared SWE-bench test patch."""
    test_patch = str(item.get("test_patch") or "")
    modified_files, new_files = _split_patch_files(test_patch)
    payload = {
        "test_patch": test_patch,
        "base_commit": str(item.get("base_commit") or ""),
        "modified_files": modified_files,
        "new_files": new_files,
    }
    encoded = base64.b64encode(
        zlib.compress(
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode(
                "utf-8"
            )
        )
    ).decode("ascii")
    return _EVAL_SETUP_SCRIPT.replace("__SWEBENCH_SETUP_PAYLOAD__", encoded)


def matches(item: dict[str, Any]) -> bool:
    """Return whether a row has a supported SWE-bench schema."""
    source = str(item.get("data_source") or "").lower().replace("-", "_")
    instance = nested_instance(item)
    return bool(
        source.startswith("swe_bench")
        or item.get("eval_script")
        or instance.get("eval_script")
        or _is_test_cmd_row(item)
        or _is_test_cmd_row(instance)
        or bool(_swebench_ma_task(item))
    )


def normalize(item: dict[str, Any]) -> NormalizedRecord:
    """Normalize one SWE-bench row into the shared task protocol."""
    row = dict(item)
    nested = _promote_nested_instance(row)
    nested = _promote_swebench_ma_task(row) or nested
    generated = not bool(row.get("eval_script"))
    eval_setup_script = ""
    if generated and _is_test_cmd_row(row):
        row["eval_script"] = build_swebench_test_cmd_eval_script(row)
        eval_setup_script = build_swebench_test_cmd_eval_setup_script(row)
    workdir = row.get("workdir") or "/testbed"
    image = row.get("image") or row.get("image_url")
    if not image and row.get("instance_id"):
        image = _build_image(row["instance_id"])
    return NormalizedRecord(
        record=canonical_record(
            dataset_id="swe_bench",
            data_source=row.get("data_source") or "swe_bench",
            instance_id=row.get("instance_id"),
            problem_statement=prompt_text(row),
            image=image,
            workdir=workdir,
            eval_script=row.get("eval_script"),
            eval_setup_script=eval_setup_script,
            gold_patch=row.get("gold_patch") or row.get("patch"),
            repo=row.get("repo"),
            base_commit=row.get("base_commit"),
            root_pre_commands=repository_setup_script(
                workdir,
                reset=True,
                setup_commands=row.get("pre_commands"),
            ),
        ),
        generated_eval_script=generated,
        nested_instance=nested,
    )
