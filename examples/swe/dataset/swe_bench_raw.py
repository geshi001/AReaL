"""Original Princeton SWE-bench rows with pinned, log-based evaluation.

Prepared MA rows deliberately remain in ``swe_bench.py``. This
adapter only handles unprepared flat rows; it never changes their grading.
"""

from __future__ import annotations

import base64
import json
import re
import shlex
import zlib
from functools import lru_cache
from pathlib import Path
from typing import Any

from examples.swe.dataset._common import (
    NormalizedRecord,
    canonical_record,
    repository_setup_script,
)
from examples.swe.dataset.parsers._swe_bench_v3_parsers import MAP_REPO_TO_PARSER
from examples.swe.dataset.parsers._swe_bench_v3_specs import (
    MAP_REPO_VERSION_TO_SPECS_PY,
)
from examples.swe.dataset.swe_bench import (
    _build_image,
    _parse_test_selectors,
    build_swebench_test_cmd_eval_setup_script,
)

HARNESS_VERSION = "SWE-bench v3.0.0"
_RAW_FIELDS = (
    "instance_id",
    "repo",
    "version",
    "base_commit",
    "problem_statement",
    "patch",
    "test_patch",
    "FAIL_TO_PASS",
    "PASS_TO_PASS",
)
_NON_TEST_EXTS = (
    ".json",
    ".png",
    "csv",
    ".txt",
    ".md",
    ".jpg",
    ".jpeg",
    ".pkl",
    ".yml",
    ".yaml",
    ".toml",
)
_CONDA_PRELUDE = (
    "source /opt/miniconda3/bin/activate\nconda activate testbed\ncd /testbed"
)
_EVAL_TEMPLATE = r"""#!/usr/bin/env bash
set -uo pipefail
python - <<'PY_AREAl_SWEBENCH_OFFICIAL'
import base64
import json
import pathlib
import subprocess
import sys
import types
import zlib

payload = json.loads(zlib.decompress(base64.b64decode("__PAYLOAD__")))
# These trusted parser modules are supplied by the dataset adapter, not the
# model's repository. No swebench installation is required in the sandbox.
package_name = "_areal_swebench_v3"
artifact_dir = pathlib.Path(payload["artifact_dir"])
package_dir = artifact_dir / package_name
package_dir.mkdir(parents=True, exist_ok=True)
(package_dir / "__init__.py").write_text("", encoding="utf-8")
for filename, source in payload["parser_sources"].items():
    (package_dir / filename).write_text(source, encoding="utf-8")
sys.path.insert(0, str(artifact_dir))
from _areal_swebench_v3._swe_bench_v3_grading import get_eval_report

result = subprocess.run(
    ["bash", "-c", payload["test_script"]],
    cwd=payload["workdir"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    universal_newlines=True,
)
output = result.stdout or ""
print(output, end="", flush=True)
log_path = artifact_dir / "aweagent-swebench-test-output.txt"
log_path.write_text(output, encoding="utf-8")
spec = types.SimpleNamespace(
    instance_id=payload["instance_id"], repo=payload["repo"],
    version=payload["version"], FAIL_TO_PASS=payload["fail_to_pass"],
    PASS_TO_PASS=payload["pass_to_pass"],
)
model_patch = (artifact_dir / "aweagent.patch").read_text(encoding="utf-8")
report_path = artifact_dir / "aweagent-swebench-report.json"
try:
    reports = get_eval_report(
        spec,
        {"instance_id":spec.instance_id, "model_patch":model_patch},
        str(log_path), include_tests_status=True,
    )
    report = reports[spec.instance_id]
except Exception as exc:
    report = {"resolved":False, "parser_error":str(exc)}
report["harness_version"] = payload["harness_version"]
report["test_exit_code"] = result.returncode
report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
print("\nSWE-bench official report: " + json.dumps(report), flush=True)
raise SystemExit(0 if report["resolved"] else 1)
PY_AREAl_SWEBENCH_OFFICIAL
"""


def matches(item: dict[str, Any]) -> bool:
    """Recognize raw flat rows without intercepting prepared legacy rows."""
    return (
        all(field in item for field in _RAW_FIELDS)
        and not item.get("extra_info")
        and not item.get("eval_script")
        and not item.get("test_cmd")
    )


def _test_directives(repo: str, test_patch: str) -> list[str]:
    """Port v3.0.0's get_test_directives (including non-test filtering)."""
    directives = re.findall(r"diff --git a/.* b/(.*)", test_patch)
    directives = [
        path
        for path in directives
        if not any(path.endswith(ext) for ext in _NON_TEST_EXTS)
    ]
    if repo == "django/django":
        directives = [
            path.removesuffix(".py").removeprefix("tests/").replace("/", ".")
            for path in directives
        ]
    if not directives:
        raise ValueError("Raw SWE-bench task has no test directives")
    return directives


@lru_cache(maxsize=1)
def _parser_sources() -> dict[str, str]:
    directory = Path(__file__).parent / "parsers"
    return {
        filename: (directory / filename).read_text(encoding="utf-8")
        for filename in (
            "_swe_bench_v3_specs.py",
            "_swe_bench_v3_parsers.py",
            "_swe_bench_v3_grading.py",
        )
    }


def build_raw_eval_script(item: dict[str, Any], *, rerun_install: bool = False) -> str:
    """Grade marked test output; use the image's installation by default."""
    repo = str(item["repo"])
    version = str(item["version"])
    if repo not in MAP_REPO_TO_PARSER:
        raise ValueError(f"No pinned SWE-bench parser for {repo}")
    try:
        spec = MAP_REPO_VERSION_TO_SPECS_PY[repo][version]
    except KeyError as exc:
        raise ValueError(f"No pinned SWE-bench spec for {repo}@{version}") from exc
    directives = _test_directives(repo, str(item["test_patch"]))
    test_cmd = spec["test_cmd"]
    if not isinstance(test_cmd, str):
        raise TypeError(f"Expected pinned Python test_cmd string for {repo}@{version}")
    commands = [_CONDA_PRELUDE]
    if rerun_install:
        commands.extend(spec.get("eval_commands", []) or [])
        if spec.get("install"):
            commands.append(str(spec["install"]))
    # Preparation failures must not fall through to misleading test output.
    preparation = "set -euo pipefail\n" + "\n".join(commands)
    script = (
        preparation + "\nset +e\n"
        "echo '>>>>> Start Test Output'\n"
        + test_cmd
        + " "
        + shlex.join(directives)
        + "\ntest_rc=$?\n"
        "echo '>>>>> End Test Output'\n"
        'exit "$test_rc"\n'
    )
    payload = {
        "harness_version": HARNESS_VERSION,
        "workdir": "/testbed",
        "artifact_dir": "/tmp",
        "instance_id": str(item["instance_id"]),
        "repo": repo,
        "version": version,
        "fail_to_pass": _parse_test_selectors(item["FAIL_TO_PASS"], "FAIL_TO_PASS"),
        "pass_to_pass": _parse_test_selectors(item["PASS_TO_PASS"], "PASS_TO_PASS"),
        "test_script": script,
        "parser_sources": _parser_sources(),
    }
    encoded = base64.b64encode(zlib.compress(json.dumps(payload).encode())).decode()
    return _EVAL_TEMPLATE.replace("__PAYLOAD__", encoded)


def normalize(item: dict[str, Any]) -> NormalizedRecord:
    """Convert raw data into the existing fresh-sandbox reward protocol."""
    base_commit = str(item["base_commit"])
    record = canonical_record(
        dataset_id="swe_bench",
        data_source=item.get("data_source") or "princeton-nlp/SWE-bench_Verified",
        instance_id=item["instance_id"],
        problem_statement=item["problem_statement"],
        image=_build_image(item["instance_id"]),
        workdir="/testbed",
        eval_script=build_raw_eval_script(item),
        eval_setup_script=build_swebench_test_cmd_eval_setup_script(item),
        gold_patch=item["patch"],
        repo=item["repo"],
        base_commit=base_commit,
        root_pre_commands=repository_setup_script(
            "/testbed",
            base_commit=base_commit,
            reset=True,
        ),
    )
    return NormalizedRecord(record=record, generated_eval_script=True)
