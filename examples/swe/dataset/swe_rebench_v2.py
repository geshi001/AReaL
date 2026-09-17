"""SWE-rebench-V2 normalization and self-contained evaluation scripts.

The evaluator mirrors ``verl-cdd9``'s :class:`SweRebenchV2Adapter` while
targeting the shell-script reward protocol consumed by AReaL-SWEAgent.
"""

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

_HUAWEI_MIRROR_PREFIX = (
    "kweecr01-w0mvk3.swr.cn-southwest-204-dev.myhuaweicloud.com/swerebenchv2/"
)
_AGENT_TEST_PATCH_PATH = "/tmp/aweagent-swe-rebench-test.patch"
_DEFAULT_PATH = (
    "/usr/local/go/bin:/go/bin:"
    "/opt/miniconda3/envs/testbed/bin:/opt/miniconda3/bin:"
    "/opt/conda/envs/testbed/bin:/opt/conda/bin:"
    "/root/.venv/bin:/root/.local/bin:/root/.cargo/bin:"
    "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
)
_PARSER_ALIASES = {
    "gotest": "parse_log_gotest",
    "pytest": "parse_log_pytest",
}

_EVAL_SETUP_TEMPLATE = r"""#!/usr/bin/env bash
set -euo pipefail
python - <<'PY_AWEAGENT_SWE_REBENCH_SETUP'
import base64
import json
import pathlib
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


for path in payload["new_files"]:
    run(
        ["git", "rm", "-f", "--cached", "--ignore-unmatch", "--", path],
        check=False,
    )
    pathlib.Path(workdir, path).unlink(missing_ok=True)

base_ref = payload["base_commit"] or "HEAD"
for path in payload["modified_files"]:
    restored = run(["git", "checkout", base_ref, "--", path], check=False)
    if restored.returncode != 0:
        restored = run(["git", "checkout", "HEAD", "--", path], check=False)
    if restored.returncode != 0:
        pathlib.Path(workdir, path).unlink(missing_ok=True)

test_patch = payload["test_patch"].rstrip("\n") + "\n"
patch_path = pathlib.Path("__PATCH_PATH__")
patch_path.write_text(test_patch, encoding="utf-8")
run(
    [
        "git",
        "apply",
        "-v",
        "--3way",
        "--recount",
        "--ignore-space-change",
        "--whitespace=nowarn",
        str(patch_path),
    ]
)
PY_AWEAGENT_SWE_REBENCH_SETUP
"""

_EVAL_TEMPLATE = r"""#!/usr/bin/env bash
set -uo pipefail
python - <<'PY_AWEAGENT_SWE_REBENCH'
import base64
import collections
import json
import os
import pathlib
import re
import subprocess
import sys
import zlib

payload = json.loads(
    zlib.decompress(base64.b64decode("__PAYLOAD__")).decode("utf-8")
)

package_dir = pathlib.Path("/tmp/aweagent_swe_rebench_parsers")
package_dir.mkdir(parents=True, exist_ok=True)
(package_dir / "__init__.py").write_text("", encoding="utf-8")
(package_dir / "_swe_rebench_log_parsers.py").write_text(
    payload["parser_core_source"], encoding="utf-8"
)
(package_dir / "swe_rebench_parsers.py").write_text(
    payload["parser_wrapper_source"], encoding="utf-8"
)
sys.path.insert(0, "/tmp")
from aweagent_swe_rebench_parsers.swe_rebench_parsers import (  # noqa: E402
    get_parser,
    normalize_test_name,
)

env = os.environ.copy()
env["PATH"] = payload["path_prefix"] + ":" + env.get("PATH", "")
java_options = env.get("_JAVA_OPTIONS", "").strip()
ipv6_option = "-Djava.net.preferIPv6Addresses=false"
if ipv6_option not in java_options:
    env["_JAVA_OPTIONS"] = (ipv6_option + " " + java_options).strip()

test_script = "set -e\n" + "\n".join(payload["test_cmd"])
result = subprocess.run(
    ["bash", "-c", test_script],
    cwd=payload["workdir"],
    env=env,
    text=True,
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
)
output = result.stdout or ""
print(output, end="")

try:
    parser = get_parser(payload["log_parser"])
    parsed = parser(output) or {}
except Exception as exc:
    print(f"SWE-rebench-V2 parser failed: {exc}", file=sys.stderr)
    raise SystemExit(1)

actual = {
    normalize_test_name(str(name)): str(status)
    for name, status in parsed.items()
    if name
}
passed = collections.Counter(
    name for name, status in actual.items() if status == "PASSED"
)


def normalize_all(names):
    return [normalize_test_name(str(name)) for name in names if name]


f2p = normalize_all(payload["fail_to_pass"])
p2p = normalize_all(payload["pass_to_pass"])
expected = collections.Counter(p2p + f2p)
missing = sorted(set(expected) - set(passed))
resolved = not missing

f2p_counter = collections.Counter(f2p)
p2p_counter = collections.Counter(p2p)
f2p_total = sum(f2p_counter.values())
p2p_total = sum(p2p_counter.values())
f2p_passed = sum(min(count, passed[name]) for name, count in f2p_counter.items())
p2p_passed = sum(min(count, passed[name]) for name, count in p2p_counter.items())
f2p_recall = f2p_passed / f2p_total if f2p_total else (1.0 if resolved else 0.0)
p2p_recall = p2p_passed / p2p_total if p2p_total else 1.0
reward = 1.0 if resolved else 0.0
if payload["reward_mode"] == "f2p":
    reward = f2p_recall if p2p_recall >= payload["p2p_gate"] else 0.0

print(
    "SWE-rebench-V2 evaluation: "
    f"resolved={resolved} score={sum(min(expected[n], passed[n]) for n in expected) / sum(expected.values()) if expected else 1.0:.6f} "
    f"reward={reward:.6f} f2p_recall={f2p_recall:.6f} "
    f"p2p_recall={p2p_recall:.6f} parsed={len(actual)} "
    f"test_rc={result.returncode}"
)
print(f"<AWEAGENT_REWARD>{reward:.17g}</AWEAGENT_REWARD>")
# Current AReaL-SWEAgent consumes only this exit status. The explicit reward in
# the marker above is reserved for a future structured evaluator protocol.
raise SystemExit(0 if resolved else 1)
PY_AWEAGENT_SWE_REBENCH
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
    try:
        return [str(item) for item in list(value) if item is not None and str(item)]
    except TypeError:
        return []


def _derive_workdir(repo: str) -> str:
    return f"/{repo.split('/', 1)[1]}" if "/" in repo else "/workspace"


def _rewrite_image(image_name: str) -> tuple[str, bool]:
    if image_name.startswith("docker.io/"):
        return _HUAWEI_MIRROR_PREFIX + image_name, True
    return image_name, False


def _split_patch_files(patch: str) -> tuple[list[str], list[str]]:
    modified: list[str] = []
    new: list[str] = []
    sections = re.split(r"(?=^diff --git )", patch or "", flags=re.MULTILINE)
    for section in sections:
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
        (parser_dir / "swe_rebench_parsers.py").read_text(encoding="utf-8"),
    )


def build_swe_rebench_v2_eval_setup_script(item: dict[str, Any]) -> str:
    test_patch = str(item.get("test_patch") or "")
    modified, new = _split_patch_files(test_patch)
    payload = {
        "workdir": str(item.get("workdir") or "/workspace"),
        "base_commit": str(item.get("base_commit") or ""),
        "test_patch": test_patch,
        "modified_files": modified,
        "new_files": new,
    }
    return _EVAL_SETUP_TEMPLATE.replace(
        "__PAYLOAD__", _encode_payload(payload)
    ).replace("__PATCH_PATH__", _AGENT_TEST_PATCH_PATH)


def build_swe_rebench_v2_eval_script(item: dict[str, Any]) -> str:
    core_source, wrapper_source = _parser_sources()
    parser_name = str(item.get("log_parser") or "")
    parser_name = _PARSER_ALIASES.get(parser_name, parser_name)
    reward_mode = (
        str(
            item.get("reward_mode")
            or os.getenv("SWE_REBENCH_REWARD_MODE", "binary")
            or "binary"
        )
        .strip()
        .lower()
    )
    try:
        p2p_gate = float(
            item.get("p2p_gate") or os.getenv("SWE_REBENCH_P2P_GATE", "1.0") or 1.0
        )
    except (TypeError, ValueError):
        p2p_gate = 1.0
    payload = {
        "workdir": str(item.get("workdir") or "/workspace"),
        "test_cmd": _as_str_list(item.get("test_cmd")),
        "log_parser": parser_name,
        "fail_to_pass": _as_str_list(item.get("fail_to_pass")),
        "pass_to_pass": _as_str_list(item.get("pass_to_pass")),
        "reward_mode": reward_mode,
        "p2p_gate": min(1.0, max(0.0, p2p_gate)),
        "path_prefix": _DEFAULT_PATH,
        "parser_core_source": core_source,
        "parser_wrapper_source": wrapper_source,
    }
    return _EVAL_TEMPLATE.replace("__PAYLOAD__", _encode_payload(payload))


def matches(item: dict[str, Any]) -> bool:
    source = str(item.get("data_source") or "").lower().replace("-", "_")
    instance = nested_instance(item)
    return bool(
        source.startswith("swe_rebench_v2")
        or instance.get("dataset_id") == "swe_rebench_v2"
        or (item.get("image_name") and item.get("install_config"))
    )


def normalize(item: dict[str, Any]) -> NormalizedRecord:
    extra_info = item.get("extra_info")
    extra_info = dict(extra_info) if isinstance(extra_info, dict) else {}
    nested = nested_instance(item)
    source = nested or dict(item)
    prepared = source.get("dataset_id") == "swe_rebench_v2"

    if prepared:
        metadata = _decode_mapping(source.get("metadata"))
        install_config = _decode_mapping(metadata.get("install_config"))
        repo = str(source.get("repo") or "")
        workdir = str(source.get("workdir") or _derive_workdir(repo))
        image = str(
            item.get("image") or extra_info.get("image") or source.get("image") or ""
        )
        test_cmd = _as_str_list(source.get("test_cmd"))
        log_parser = str(
            source.get("log_parser") or install_config.get("log_parser") or ""
        )
        fail_to_pass = _as_str_list(source.get("fail_to_pass"))
        pass_to_pass = _as_str_list(source.get("pass_to_pass"))
        gold_patch = source.get("gold_patch")
    else:
        install_config = _decode_mapping(source.get("install_config"))
        repo = str(source.get("repo") or "")
        workdir = _derive_workdir(repo)
        image = str(source.get("image_name") or "")
        test_cmd = _as_str_list(install_config.get("test_cmd"))
        log_parser = str(install_config.get("log_parser") or "")
        fail_to_pass = _as_str_list(source.get("FAIL_TO_PASS"))
        pass_to_pass = _as_str_list(source.get("PASS_TO_PASS"))
        gold_patch = source.get("patch")

    image, rewritten = _rewrite_image(image)
    normalized = {
        "workdir": workdir,
        "base_commit": source.get("base_commit"),
        "test_patch": source.get("test_patch"),
        "test_cmd": test_cmd,
        "log_parser": log_parser,
        "fail_to_pass": fail_to_pass,
        "pass_to_pass": pass_to_pass,
        "reward_mode": source.get("reward_mode"),
        "p2p_gate": source.get("p2p_gate"),
    }
    supplied_eval_script = item.get("eval_script") or source.get("eval_script")
    supplied_eval_setup = item.get("eval_setup_script") or source.get(
        "eval_setup_script"
    )
    eval_script = supplied_eval_script or build_swe_rebench_v2_eval_script(normalized)
    eval_setup_script = supplied_eval_setup or build_swe_rebench_v2_eval_setup_script(
        normalized
    )

    return NormalizedRecord(
        record=canonical_record(
            dataset_id="swe_rebench_v2",
            data_source=item.get("data_source") or "swe_rebench_v2",
            instance_id=source.get("instance_id"),
            problem_statement=source.get("problem_statement") or prompt_text(item),
            image=image,
            workdir=workdir,
            eval_script=eval_script,
            eval_setup_script=eval_setup_script,
            gold_patch=gold_patch,
            repo=repo,
            base_commit=source.get("base_commit"),
            root_pre_commands=repository_setup_script(
                workdir,
                reset=True,
                setup_commands="git clean -fd -- '*.tar.gz' '*.tgz'",
            ),
        ),
        generated_eval_script=not bool(supplied_eval_script),
        nested_instance=bool(nested),
        rewritten_image=rewritten,
    )
