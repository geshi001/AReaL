"""R2E-Gym normalization and self-contained evaluation scripts."""

from __future__ import annotations

import base64
import json
import zlib
from typing import Any

from examples.swe.dataset._common import (
    NormalizedRecord,
    canonical_record,
    nested_instance,
    prompt_text,
    remove_future_commits_script,
)

WORKDIR = "/testbed"
PATCH_EXCLUDES = ("run_tests.sh", "install.sh", "r2e_tests")
TEST_TIMEOUT_SECONDS = 300
PARQUET_COLUMNS = (
    "data_source",
    "raw_prompt",
    "extra_info.gt_patch",
    "extra_info.image",
    "extra_info.split",
    "extra_info.instance.commit_hash",
    "extra_info.instance.docker_image",
    "extra_info.instance.expected_output_json",
    "extra_info.instance.instance_id",
    "extra_info.instance.parsed_commit_content",
    "extra_info.instance.problem_statement",
    "extra_info.instance.repo_name",
)

# R2E-Gym keeps its verifier inside the task image. Move it out of the agent's
# workspace before rollout, as the reference UnifiedEvaluator does. This script
# is run as root in both rollout and fresh evaluation sandboxes.
_ENV_SETUP_COMMANDS = r"""
if [[ -d /testbed/.venv ]]; then
    ln -sfn /testbed/.venv /root/.venv
    mkdir -p /root/.local/bin
    if [[ -e /testbed/.venv/bin/python ]]; then
        ln -sf /testbed/.venv/bin/python /root/.local/bin/python
        ln -sf /testbed/.venv/bin/python /root/.local/bin/python3
    fi
    find /testbed/.venv/bin -type f -executable \
        -exec ln -sf {} /root/.local/bin/ \; 2>/dev/null || true
    /testbed/.venv/bin/python -c 'import chardet' 2>/dev/null || \
        (uv pip install --python /testbed/.venv/bin/python chardet 2>/dev/null || \
         /testbed/.venv/bin/python -m pip install chardet 2>/dev/null || true)
fi

find /testbed -name '*.pyc' -delete 2>/dev/null || true
find /testbed -name '__pycache__' -exec rm -rf {} + 2>/dev/null || true
find /r2e_tests -name '*.pyc' -delete 2>/dev/null || true
find /r2e_tests -name '__pycache__' -exec rm -rf {} + 2>/dev/null || true

if [[ ! -e /root/run_tests.sh ]]; then
    for candidate in /testbed/run_tests.sh /run_tests.sh; do
        if [[ -e "$candidate" ]]; then
            mv "$candidate" /root/run_tests.sh
            break
        fi
    done
fi
if [[ -e /testbed/install.sh && ! -e /root/install.sh ]]; then
    mv /testbed/install.sh /root/install.sh
fi
if [[ ! -e /root/r2e_tests ]]; then
    for candidate in /testbed/r2e_tests /r2e_tests; do
        if [[ -e "$candidate" || -L "$candidate" ]]; then
            mv "$candidate" /root/r2e_tests
            break
        fi
    done
fi
if [[ -e /root/r2e_tests ]]; then
    ln -sfn /root/r2e_tests /testbed/r2e_tests
fi
""".strip()

ROOT_PRE_COMMANDS = f"{_ENV_SETUP_COMMANDS}\n\n{remove_future_commits_script(WORKDIR)}"

# Generic AReaL grading applies the submitted patch before eval_setup_script.
# Re-establish R2E's trusted infrastructure afterwards, matching verl's
# unconditional skip_files filtering for the files that determine the oracle.
EVAL_SETUP_SCRIPT = r"""#!/usr/bin/env bash
set -euo pipefail
rm -f /testbed/run_tests.sh /testbed/install.sh
rm -rf /testbed/r2e_tests
if [[ -e /root/r2e_tests ]]; then
    ln -sfn /root/r2e_tests /testbed/r2e_tests
fi
test -f /root/run_tests.sh
"""

_EVAL_SCRIPT = r"""#!/usr/bin/env bash
set -uo pipefail
export PATH="/testbed/.venv/bin:/root/.local/bin:${PATH}"

runner=""
for candidate in /root/run_tests.sh /run_tests.sh /testbed/run_tests.sh; do
    if [[ -f "$candidate" ]]; then
        runner="$candidate"
        break
    fi
done
if [[ -z "$runner" ]]; then
    echo "R2E-Gym run_tests.sh was not found" >&2
    exit 1
fi

set +e
timeout --signal=TERM --kill-after=10s __R2E_GYM_TEST_TIMEOUT__s \
    bash "$runner" > /tmp/aweagent-r2e-test-output.log 2>&1
test_rc=$?
set -e
cat /tmp/aweagent-r2e-test-output.log

python_bin=/testbed/.venv/bin/python
if [[ ! -x "$python_bin" ]]; then
    python_bin=python3
fi
"$python_bin" - "$test_rc" <<'PY_AWEAGENT_R2E_GYM'
import base64
import json
import pathlib
import re
import sys
import zlib

payload = json.loads(
    zlib.decompress(base64.b64decode("__R2E_GYM_PAYLOAD__")).decode("utf-8")
)
expected_raw = payload["expected_output"]
if expected_raw is None:
    for candidate in (
        "/root/expected_test_output.json",
        "/expected_test_output.json",
        "/testbed/expected_test_output.json",
    ):
        path = pathlib.Path(candidate)
        if path.is_file():
            expected_raw = json.loads(path.read_text(encoding="utf-8"))
            break
if not isinstance(expected_raw, dict) or not expected_raw:
    print(
        "R2E-Gym expected_output_json is missing or invalid and no "
        "expected_test_output.json was found",
        file=sys.stderr,
    )
    raise SystemExit(1)
test_output = pathlib.Path("/tmp/aweagent-r2e-test-output.log").read_text(
    encoding="utf-8", errors="replace"
)
test_output = re.sub(r"\x1b\[[0-9;]*m|\r", "", test_output)


def parse_pytest_output(log):
    results = {}
    if not log or "short test summary info" not in log:
        return results
    summary = log.split("short test summary info", 1)[1].strip()
    for line in summary.splitlines():
        if "PASSED" in line:
            test_name = ".".join(line.split("::")[1:])
            results[test_name] = "PASSED"
        elif "FAILED" in line:
            test_name = ".".join(line.split("::")[1:]).split(" - ")[0]
            results[test_name] = "FAILED"
        elif "ERROR" in line:
            test_name = ".".join(line.split("::")[1:]).split(" - ")[0]
            results[test_name] = "ERROR"
    return results


def canonicalize(mapping):
    ansi = re.compile(r"\u001b\[\d+m")
    cleaned = {ansi.sub("", key): value for key, value in mapping.items()}
    return {key.split(" - ")[0]: cleaned[key] for key in sorted(cleaned)}


actual = canonicalize(parse_pytest_output(test_output))
expected = canonicalize(expected_raw)
keys = sorted(set(actual) | set(expected))
matched = sum(actual.get(key) == expected.get(key) for key in keys)
score = matched / len(keys) if keys else 1.0
resolved = score == 1.0
print(
    f"R2E-Gym evaluation: resolved={resolved} score={score:.6f} "
    f"test_rc={sys.argv[1]} actual={len(actual)} expected={len(expected)}"
)
if not resolved:
    mismatches = [
        {"test": key, "actual": actual.get(key), "expected": expected.get(key)}
        for key in keys
        if actual.get(key) != expected.get(key)
    ]
    print(json.dumps({"mismatches": mismatches[:20]}, ensure_ascii=False))
raise SystemExit(0 if resolved else 1)
PY_AWEAGENT_R2E_GYM
"""


def _format_diff_range(value: dict[str, Any]) -> str:
    if value.get("length") is None:
        return str(value["start"])
    return f"{value['start']},{value['length']}"


def _reconstruct_file_patch(file_diff: dict[str, Any]) -> str:
    """Rebuild one R2E-Gym ``FileDiff`` as a unified diff, matching verl."""
    header = file_diff.get("header") or {}
    file_info = header.get("file") or {}
    file_path = str(file_info.get("path") or "")
    patch = f"diff --git a/{file_path} b/{file_path}\n"

    misc_line = header.get("misc_line")
    if misc_line:
        patch += f"{misc_line}\n"

    index_line = file_diff.get("index_line")
    if index_line:
        mode = str(index_line.get("mode") or "")
        patch += (
            f"index {index_line['old_commit_hash']}..{index_line['new_commit_hash']}"
            f"{' ' if mode else ''}{mode}\n"
        )

    if file_diff.get("is_binary_file"):
        patch += f"{file_diff.get('binary_line') or ''}\n"

    minus_file = file_diff.get("minus_file")
    plus_file = file_diff.get("plus_file")
    if minus_file and plus_file:
        patch += f"--- {minus_file['path']}\n+++ {plus_file['path']}\n"

    for hunk in file_diff.get("hunks") or []:
        descriptor = hunk["descriptor"]
        patch += (
            f"@@ -{_format_diff_range(descriptor['old_range'])} "
            f"+{_format_diff_range(descriptor['new_range'])} @@"
        )
        if descriptor.get("section"):
            patch += f" {descriptor['section']}"
        patch += "\n"

        for line in (hunk.get("line_group") or {}).get("all_lines") or []:
            prefix = {
                "context": " ",
                "added": "+",
                "deleted": "-",
                "note": "\\ ",
            }.get(line["type"])
            if prefix is not None:
                patch += f"{prefix}{line['content']}\n"

    return patch


def _extract_gt_patch(item: dict[str, Any]) -> str:
    raw_content = item.get("parsed_commit_content") or item.get("parsed_commit")
    if not raw_content:
        return ""
    commit = json.loads(raw_content) if isinstance(raw_content, str) else raw_content

    patch = ""
    for file_diff in commit.get("file_diffs") or []:
        path = str(
            ((file_diff.get("header") or {}).get("file") or {}).get("path") or ""
        )
        if path.endswith(".py"):
            patch += _reconstruct_file_patch(file_diff)
    return patch


def _instance_id(item: dict[str, Any]) -> str:
    repo = str(item.get("repo_name") or "unknown")
    commit = str(item.get("commit_hash") or "unknown")[:12]
    return f"{repo}__{commit}"


def build_r2e_gym_eval_script(item: dict[str, Any]) -> str:
    """Build the binary ``resolved`` reward used by verl's OpenCode loop."""
    expected_output = item.get("expected_output_json")
    if isinstance(expected_output, str):
        if expected_output.strip():
            try:
                expected_output = json.loads(expected_output)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid R2E-Gym expected_output_json: {exc}"
                ) from exc
        else:
            expected_output = None
    if expected_output is not None and (
        not isinstance(expected_output, dict) or not expected_output
    ):
        raise ValueError("R2E-Gym expected_output_json must be a non-empty mapping")

    payload = {"expected_output": expected_output}
    encoded = base64.b64encode(
        zlib.compress(
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode(
                "utf-8"
            )
        )
    ).decode("ascii")
    return _EVAL_SCRIPT.replace("__R2E_GYM_PAYLOAD__", encoded).replace(
        "__R2E_GYM_TEST_TIMEOUT__", str(TEST_TIMEOUT_SECONDS)
    )


def matches(item: dict[str, Any]) -> bool:
    """Return whether a row has the R2E-Gym rollout schema."""
    source = str(item.get("data_source") or "").lower().replace("-", "_")
    instance = nested_instance(item)
    return source.startswith("r2e_gym") or bool(
        instance.get("expected_output_json") and instance.get("docker_image")
    )


def normalize(item: dict[str, Any]) -> NormalizedRecord:
    """Normalize one R2E-Gym row into the shared task protocol."""
    extra_info = item.get("extra_info")
    extra_info = dict(extra_info) if isinstance(extra_info, dict) else {}
    instance = nested_instance(item) or item
    image = item.get("image") or extra_info.get("image")
    if not image and instance.get("docker_image"):
        image = (
            "kweecr01-w0mvk3.swr.cn-southwest-204-dev.myhuaweicloud.com/"
            f"swe_rl/{instance['docker_image']}"
        )
    eval_script = item.get("eval_script") or build_r2e_gym_eval_script(instance)
    gold_patch = _extract_gt_patch(instance)
    repo_name = str(instance.get("repo_name") or "")
    return NormalizedRecord(
        record=canonical_record(
            dataset_id="r2e_gym",
            data_source=item.get("data_source") or "r2e_gym",
            instance_id=_instance_id(instance),
            problem_statement=(
                instance.get("problem_statement")
                or instance.get("prompt")
                or prompt_text(item)
            ),
            image=image,
            workdir=WORKDIR,
            eval_script=eval_script,
            eval_setup_script=EVAL_SETUP_SCRIPT,
            gold_patch=(
                gold_patch or extra_info.get("gt_patch") or item.get("gt_patch")
            ),
            repo=f"namanjain12/{repo_name}" if repo_name else "",
            base_commit=instance.get("commit_hash"),
            root_pre_commands=ROOT_PRE_COMMANDS,
            patch_exclude_paths=PATCH_EXCLUDES,
        ),
        generated_eval_script=not bool(item.get("eval_script")),
        nested_instance=instance is not item,
    )
