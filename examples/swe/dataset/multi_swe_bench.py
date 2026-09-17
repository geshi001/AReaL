"""Multi-SWE-bench Go normalization and self-contained evaluation scripts."""

from __future__ import annotations

import base64
import json
import os
import re
import zlib
from pathlib import Path
from typing import Any

from examples.swe.dataset._common import (
    NormalizedRecord,
    canonical_record,
    nested_instance,
    prompt_text,
    repository_setup_script,
)

_IMAGE_REGISTRY = os.getenv(
    "MSWEBENCH_IMAGE_REGISTRY",
    "kweecr01-w0mvk3.swr.cn-southwest-204-dev.myhuaweicloud.com/mswebench",
).rstrip("/")
_TEST_CMD = ["go test -v -count=1 ./..."]
_GO_PATH = "/usr/local/go/bin:/go/bin"
_SUBTEST_COLLAPSE_REPOS = frozenset({"grpc/grpc-go", "zeromicro/go-zero"})
_IGNORED_TEST_EXACT = frozenset({"TestPortForwarderStart"})
_IGNORED_TEST_PREFIXES = (
    "TestNewLiveSigstoreVerifier",
    "TestTUFRootVerify",
    "TestGetTrustedRoot",
    "TestAdaptiveShedder",
    "TestRollingWindow",
    "TestGoogleBreaker",
)

_EVAL_SETUP_TEMPLATE = r"""#!/usr/bin/env bash
set -euo pipefail
python - <<'PY_AWEAGENT_MULTI_SWE_SETUP'
import base64
import json
import pathlib
import shlex
import subprocess
import zlib

payload = json.loads(
    zlib.decompress(base64.b64decode("__PAYLOAD__")).decode("utf-8")
)
workdir = payload["workdir"]


def run(command, *, check=True):
    result = subprocess.run(
        command,
        cwd=workdir,
        shell=isinstance(command, str),
        executable="/bin/bash" if isinstance(command, str) else None,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if result.stdout:
        print(result.stdout, end="")
    if result.stderr:
        print(result.stderr, end="", file=__import__("sys").stderr)
    if check and result.returncode != 0:
        raise SystemExit(result.returncode)
    return result


for path in payload["modified_files"]:
    run(["git", "checkout", payload["base_commit"] or "HEAD", "--", path])
for path in payload["new_files"]:
    pathlib.Path(workdir, path).unlink(missing_ok=True)

patch_path = pathlib.Path("/tmp/aweagent-multi-swe-test.patch")
patch_path.write_text(payload["test_patch"].rstrip("\n") + "\n", encoding="utf-8")
quoted = shlex.quote(str(patch_path))
strategies = [
    f"git apply --verbose {quoted}",
    f"git apply --verbose --3way {quoted}",
    f"git apply --verbose --ignore-space-change --ignore-whitespace {quoted}",
    f"git apply --verbose --3way --ignore-space-change --ignore-whitespace {quoted}",
    f"patch --batch --fuzz=5 -p1 -i {quoted}",
]
for command in strategies:
    result = run(command, check=False)
    if result.returncode == 0:
        break
else:
    raise SystemExit(result.returncode)
PY_AWEAGENT_MULTI_SWE_SETUP
"""

_EVAL_TEMPLATE = r"""#!/usr/bin/env bash
set -uo pipefail
python - <<'PY_AWEAGENT_MULTI_SWE'
import base64
import json
import os
import pathlib
import subprocess
import sys
import zlib

payload = json.loads(
    zlib.decompress(base64.b64decode("__PAYLOAD__")).decode("utf-8")
)
package_dir = pathlib.Path("/tmp/aweagent_multi_swe_parsers")
package_dir.mkdir(parents=True, exist_ok=True)
(package_dir / "__init__.py").write_text("", encoding="utf-8")
(package_dir / "_swe_rebench_log_parsers.py").write_text(
    payload["parser_core_source"], encoding="utf-8"
)
(package_dir / "multi_swe_bench_parsers.py").write_text(
    payload["parser_source"], encoding="utf-8"
)
sys.path.insert(0, "/tmp")
from aweagent_multi_swe_parsers.multi_swe_bench_parsers import (  # noqa: E402
    get_parser,
)

env = os.environ.copy()
env["PATH"] = payload["go_path"] + ":" + env.get("PATH", "")
result = subprocess.run(
    ["bash", "-c", "\n".join(payload["test_cmd"])],
    cwd=payload["workdir"],
    env=env,
    text=True,
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
)
output = result.stdout or ""
print(output, end="")

try:
    status_map = get_parser(payload["log_parser"])(output) or {}
except Exception as exc:
    print(f"Multi-SWE-bench parser failed: {exc}", file=sys.stderr)
    raise SystemExit(1)
passed = {name for name, status in status_map.items() if status == "PASSED"}

expected = payload["fail_to_pass"] + payload["pass_to_pass"]
missing = [name for name in expected if name not in passed]
resolved = bool(expected) and not missing
score = sum(name in passed for name in expected) / len(expected) if expected else 0.0
print(
    "Multi-SWE-bench evaluation: "
    f"resolved={resolved} score={score:.6f} parsed="
    f"{len(status_map)} test_rc={result.returncode}"
)
if missing:
    print(json.dumps({"missing": missing[:50]}, ensure_ascii=False))
raise SystemExit(0 if resolved else 1)
PY_AWEAGENT_MULTI_SWE
"""


def _decode_mapping(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return dict(value)
    if isinstance(value, str) and value.strip():
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return {}
        return dict(parsed) if isinstance(parsed, dict) else {}
    return {}


def _as_str_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return []
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            return [stripped]
        if isinstance(parsed, str):
            return [parsed] if parsed else []
        value = parsed
    if isinstance(value, dict):
        return [str(key) for key in value if key is not None and str(key).strip()]
    try:
        return [
            str(item) for item in list(value) if item is not None and str(item).strip()
        ]
    except TypeError:
        return []


def _fail_to_pass_tests(raw: dict[str, Any]) -> list[str]:
    fixed = _as_str_list(raw.get("fixed_tests"))
    if fixed:
        return fixed
    return list(
        dict.fromkeys(
            _as_str_list(raw.get("f2p_tests")) + _as_str_list(raw.get("n2p_tests"))
        )
    )


def _build_problem_statement(raw: dict[str, Any]) -> str:
    parts: list[str] = []
    issues = raw.get("resolved_issues") or []
    if isinstance(issues, str):
        try:
            issues = json.loads(issues)
        except json.JSONDecodeError:
            issues = []
    if isinstance(issues, list):
        for issue in issues:
            if not isinstance(issue, dict):
                continue
            title = str(issue.get("title") or "").strip()
            body = str(issue.get("body") or "").strip()
            number = issue.get("number")
            header = f"Issue #{number}: {title}" if number is not None else title
            if header:
                parts.append(header)
            if body:
                parts.append(body)
    if not parts:
        for key in ("title", "body"):
            value = str(raw.get(key) or "").strip()
            if value:
                parts.append(value)
    return "\n\n".join(parts)


def _is_ignored_test(name: str) -> bool:
    base = name.split("/", 1)[0]
    return bool(
        name in _IGNORED_TEST_EXACT
        or base in _IGNORED_TEST_EXACT
        or any(
            name.startswith(prefix) or base.startswith(prefix)
            for prefix in _IGNORED_TEST_PREFIXES
        )
    )


def _filter_ignored_tests(names: list[str]) -> list[str]:
    return [name for name in names if not _is_ignored_test(name)]


def _split_patch_files(patch: str) -> tuple[list[str], list[str]]:
    modified: list[str] = []
    new: list[str] = []
    for section in re.split(r"(?=^diff --git )", patch or "", flags=re.MULTILINE):
        match = re.search(r"^diff --git a/(.+?) b/(.+?)\s*$", section, re.MULTILINE)
        if match is None:
            continue
        minus = re.search(r"^--- (.+?)\s*$", section, re.MULTILINE)
        (
            new if minus is not None and minus.group(1) == "/dev/null" else modified
        ).append(match.group(2))
    return modified, new


def _encode_payload(payload: dict[str, Any]) -> str:
    return base64.b64encode(
        zlib.compress(
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()
        )
    ).decode("ascii")


def _parser_sources() -> tuple[str, str]:
    parser_dir = Path(__file__).with_name("parsers")
    return (
        (parser_dir / "_swe_rebench_log_parsers.py").read_text(encoding="utf-8"),
        (parser_dir / "multi_swe_bench_parsers.py").read_text(encoding="utf-8"),
    )


def build_multi_swe_bench_eval_setup_script(item: dict[str, Any]) -> str:
    test_patch = str(item.get("test_patch") or "")
    modified, new = _split_patch_files(test_patch)
    payload = {
        "workdir": str(item.get("workdir") or "/workspace"),
        "base_commit": str(item.get("base_commit") or ""),
        "test_patch": test_patch,
        "modified_files": modified,
        "new_files": new,
    }
    return _EVAL_SETUP_TEMPLATE.replace("__PAYLOAD__", _encode_payload(payload))


def build_multi_swe_bench_eval_script(item: dict[str, Any]) -> str:
    core_source, parser_source = _parser_sources()
    payload = {
        "workdir": str(item.get("workdir") or "/workspace"),
        "test_cmd": _as_str_list(item.get("test_cmd")) or list(_TEST_CMD),
        "fail_to_pass": _filter_ignored_tests(_as_str_list(item.get("fail_to_pass"))),
        "pass_to_pass": _filter_ignored_tests(_as_str_list(item.get("pass_to_pass"))),
        "log_parser": str(item.get("log_parser") or "mswebench_go_cli"),
        "go_path": _GO_PATH,
        "parser_core_source": core_source,
        "parser_source": parser_source,
    }
    return _EVAL_TEMPLATE.replace("__PAYLOAD__", _encode_payload(payload))


def matches(item: dict[str, Any]) -> bool:
    source = str(item.get("data_source") or "").lower().replace("-", "_")
    instance = nested_instance(item)
    return bool(
        source.startswith("multi_swe_bench")
        or instance.get("dataset_id") == "multi_swe_bench"
        or (item.get("org") and item.get("repo") and item.get("number") is not None)
    )


def normalize(item: dict[str, Any]) -> NormalizedRecord:
    extra_info = item.get("extra_info")
    extra_info = dict(extra_info) if isinstance(extra_info, dict) else {}
    nested = nested_instance(item)
    source = nested or dict(item)
    prepared = source.get("dataset_id") == "multi_swe_bench"

    if prepared:
        metadata = _decode_mapping(source.get("metadata"))
        repo = str(source.get("repo") or "")
        repo_name = str(metadata.get("repo_name") or repo.rsplit("/", 1)[-1])
        workdir = str(source.get("workdir") or f"/home/{repo_name}")
        image = str(
            item.get("image") or extra_info.get("image") or source.get("image") or ""
        )
        fail_to_pass = _as_str_list(source.get("fail_to_pass"))
        pass_to_pass = _as_str_list(source.get("pass_to_pass"))
        test_cmd = _as_str_list(source.get("test_cmd")) or list(_TEST_CMD)
        log_parser = str(source.get("log_parser") or "")
        problem_statement = source.get("problem_statement") or prompt_text(item)
        gold_patch = source.get("gold_patch")
    else:
        org = str(source.get("org") or "").strip()
        repo_name = str(source.get("repo") or "").strip()
        number = source.get("number")
        if not org or not repo_name or number is None:
            raise ValueError("Multi-SWE-bench row requires org, repo, and number")
        repo = f"{org}/{repo_name}"
        workdir = f"/home/{repo_name}"
        image = str(
            item.get("image")
            or extra_info.get("image")
            or f"{_IMAGE_REGISTRY}/{org}_m_{repo_name}:pr-{number}".lower()
        )
        fail_to_pass = _fail_to_pass_tests(source)
        pass_to_pass = _as_str_list(source.get("p2p_tests"))
        test_cmd = list(_TEST_CMD)
        log_parser = (
            "mswebench_go_sub"
            if repo in _SUBTEST_COLLAPSE_REPOS
            else "mswebench_go_cli"
        )
        problem_statement = _build_problem_statement(source) or prompt_text(item)
        gold_patch = source.get("fix_patch")

    fail_to_pass = _filter_ignored_tests(fail_to_pass)
    pass_to_pass = _filter_ignored_tests(pass_to_pass)
    normalized = {
        "workdir": workdir,
        "base_commit": source.get("base_commit")
        or (_decode_mapping(source.get("base")).get("sha")),
        "test_patch": source.get("test_patch"),
        "test_cmd": test_cmd,
        "fail_to_pass": fail_to_pass,
        "pass_to_pass": pass_to_pass,
        "log_parser": log_parser,
    }
    supplied_eval_script = item.get("eval_script") or source.get("eval_script")
    supplied_eval_setup = item.get("eval_setup_script") or source.get(
        "eval_setup_script"
    )
    eval_script = supplied_eval_script or build_multi_swe_bench_eval_script(normalized)
    eval_setup_script = supplied_eval_setup or build_multi_swe_bench_eval_setup_script(
        normalized
    )
    instance_id = source.get("instance_id")
    if not instance_id and not prepared:
        instance_id = f"{source['org']}__{source['repo']}-{source['number']}"

    return NormalizedRecord(
        record=canonical_record(
            dataset_id="multi_swe_bench",
            data_source=item.get("data_source") or "multi_swe_bench",
            instance_id=instance_id,
            problem_statement=problem_statement,
            image=image,
            workdir=workdir,
            eval_script=eval_script,
            eval_setup_script=eval_setup_script,
            gold_patch=gold_patch,
            repo=repo,
            base_commit=normalized["base_commit"],
            root_pre_commands=repository_setup_script(workdir, reset=True),
        ),
        generated_eval_script=not bool(supplied_eval_script),
        nested_instance=bool(nested),
    )
