"""Scale-SWE normalization and self-contained evaluation scripts."""

from __future__ import annotations

import base64
import json
import zlib
from typing import Any

from examples.swe.dataset._common import (
    NormalizedRecord,
    canonical_record,
    prompt_text,
    repository_setup_script,
)

_PUBLIC_IMAGE_PREFIX = "aweaiteam/scaleswe:"
_SWEREX_IMAGE_PREFIX = (
    "kweecr01-w0mvk3.swr.cn-southwest-204-dev.myhuaweicloud.com/"
    "scaleswe/aweaiteam/scaleswe:"
)

_EVAL_SETUP_SCRIPT = r"""#!/usr/bin/env bash
set -euo pipefail
python - <<'PY_AWEAGENT_SCALESWE_SETUP'
import base64
import json
import pathlib
import subprocess
import sys
import zlib

payload = json.loads(
    zlib.decompress(base64.b64decode("__SCALESWE_SETUP_PAYLOAD__")).decode("utf-8")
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


# This script runs as root after the model patch is applied. Restore all tracked
# tests, then install the trusted Scale-SWE grading assets while they are still
# root-controlled. The evaluator executes them afterwards in the same root-only
# sandbox model used by verl-cdd9.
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

f2p_patch = payload["f2p_patch"]
if f2p_patch:
    patch_path = pathlib.Path("/tmp/aweagent-scaleswe-f2p.patch")
    patch_path.write_text(f2p_patch, encoding="utf-8")
    apply_attempts = [
        ["git", "apply", "--3way", "--whitespace=nowarn", str(patch_path)],
        ["git", "apply", "--whitespace=nowarn", str(patch_path)],
        ["patch", "-p1", "--no-backup-if-mismatch", "-i", str(patch_path)],
    ]
    for command in apply_attempts:
        result = run(command, check=False)
        if result.returncode == 0:
            break
    else:
        print("Scale-SWE f2p_patch failed to apply", file=sys.stderr)
        raise SystemExit(1)

f2p_script = payload["f2p_script"]
if f2p_script:
    pathlib.Path("test_fail_to_pass.py").write_text(f2p_script, encoding="utf-8")
PY_AWEAGENT_SCALESWE_SETUP
"""

_EVAL_SCRIPT = r"""#!/usr/bin/env bash
set -euo pipefail
python - <<'PY_AWEAGENT_SCALESWE'
import base64
import json
import sys
import zlib

payload = json.loads(
    zlib.decompress(base64.b64decode("__SCALESWE_PAYLOAD__")).decode("utf-8")
)

test_ids = payload["test_ids"]
if not test_ids:
    print("Scale-SWE row has no FAIL_TO_PASS or PASS_TO_PASS tests", file=sys.stderr)
    raise SystemExit(1)

import pytest

args = [
    "-vv",
    "--junitxml=/tmp/aweagent-scaleswe-results.xml",
    "-o",
    "addopts=",
    "--rootdir=.",
    *test_ids,
]
return_code = int(pytest.main(args))
print("<pytest>true</pytest>" if return_code == 0 else "<pytest>false</pytest>")
raise SystemExit(return_code)
PY_AWEAGENT_SCALESWE
"""


def _parse_test_ids(raw: Any) -> list[str]:
    if not raw:
        return []
    if isinstance(raw, list):
        return [str(test_id).strip() for test_id in raw if test_id]
    if not isinstance(raw, str):
        raise TypeError(f"Expected test IDs as a string or list, got {type(raw)}")

    value = raw.strip()
    if not value:
        return []
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        return [value]
    if isinstance(parsed, list):
        return [str(test_id).strip() for test_id in parsed if test_id]
    if isinstance(parsed, str) and parsed:
        return [parsed]
    return [value]


def matches(item: dict[str, Any]) -> bool:
    """Return whether a row has the public Scale-SWE evaluation schema."""
    return (
        "FAIL_TO_PASS" in item
        and "PASS_TO_PASS" in item
        and ("f2p_patch" in item or "f2p_script" in item)
    )


def _rewrite_image_url(item: dict[str, Any]) -> bool:
    image_url = item.get("image_url")
    if not isinstance(image_url, str) or not image_url.startswith(_PUBLIC_IMAGE_PREFIX):
        return False

    tag = image_url.removeprefix(_PUBLIC_IMAGE_PREFIX)
    if not tag:
        return False

    item["image_url"] = f"{_SWEREX_IMAGE_PREFIX}{tag}"
    return True


def build_scaleswe_eval_script(item: dict[str, Any]) -> str:
    """Build a self-contained binary-reward script from a Scale-SWE row."""
    payload = {
        "f2p_patch": str(item.get("f2p_patch") or ""),
        "f2p_script": str(item.get("f2p_script") or ""),
        "test_ids": _parse_test_ids(item.get("FAIL_TO_PASS"))
        + _parse_test_ids(item.get("PASS_TO_PASS")),
    }
    encoded = base64.b64encode(
        zlib.compress(
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode(
                "utf-8"
            )
        )
    ).decode("ascii")
    return _EVAL_SCRIPT.replace("__SCALESWE_PAYLOAD__", encoded)


def build_scaleswe_eval_setup_script(item: dict[str, Any]) -> str:
    """Build the trusted root setup for Scale-SWE grading assets."""
    payload = {
        "f2p_patch": str(item.get("f2p_patch") or ""),
        "f2p_script": str(item.get("f2p_script") or ""),
    }
    encoded = base64.b64encode(
        zlib.compress(
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode(
                "utf-8"
            )
        )
    ).decode("ascii")
    return _EVAL_SETUP_SCRIPT.replace("__SCALESWE_SETUP_PAYLOAD__", encoded)


def normalize(item: dict[str, Any]) -> NormalizedRecord:
    """Normalize one Scale-SWE row into the shared task protocol."""
    row = dict(item)
    rewritten = _rewrite_image_url(row)
    generated = not bool(row.get("eval_script"))
    eval_script = row.get("eval_script") or build_scaleswe_eval_script(row)
    user = str(row.get("user") or "")
    repo = str(row.get("repo") or "")
    workdir = row.get("workdir") or "/testbed"
    base_commit = row.get("parent_commit") or row.get("base_commit")
    return NormalizedRecord(
        record=canonical_record(
            dataset_id="scale_swe",
            data_source=row.get("data_source") or "scale_swe",
            instance_id=row.get("instance_id"),
            problem_statement=prompt_text(row),
            image=row.get("image") or row.get("image_url"),
            workdir=workdir,
            eval_script=eval_script,
            eval_setup_script=build_scaleswe_eval_setup_script(row),
            gold_patch=row.get("patch") or row.get("fix_patch"),
            repo=f"{user}/{repo}" if user and repo else repo,
            base_commit=base_commit,
            root_pre_commands=repository_setup_script(
                workdir,
                base_commit=base_commit,
                setup_commands=row.get("pre_commands"),
            ),
        ),
        generated_eval_script=generated,
        rewritten_image=rewritten,
    )
