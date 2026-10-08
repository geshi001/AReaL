"""Regression tests for the original-schema path and legacy-path isolation."""

import base64
import json
import subprocess
import zlib

import pytest

from examples.swe.dataset import _normalize_swe_row, swe_bench, swe_bench_raw
from examples.swe.dataset.parsers._swe_bench_v3_grading import (
    EvalType,
    get_eval_tests_report,
    get_resolution_status,
)
from examples.swe.dataset.parsers._swe_bench_v3_parsers import MAP_REPO_TO_PARSER


def _raw_row(**overrides):
    row = {
        "instance_id": "astropy__astropy-12907",
        "repo": "astropy/astropy",
        "version": "4.3",
        "base_commit": "abc123",
        "patch": "gold patch",
        "problem_statement": "Fix the issue.",
        "test_patch": (
            "diff --git a/tests/test_a.py b/tests/test_a.py\n"
            "--- a/tests/test_a.py\n+++ b/tests/test_a.py\n"
            "@@ -1 +1 @@\n-old\n+new\n"
        ),
        "FAIL_TO_PASS": '["tests/test_a.py::test_fix"]',
        "PASS_TO_PASS": '["tests/test_a.py::test_keep"]',
    }
    row.update(overrides)
    return row


def test_raw_original_schema_builds_official_evaluator():
    """An unprepared row is identified without data_source or test_cmd."""
    row = _raw_row()
    assert swe_bench_raw.matches(row)
    result = _normalize_swe_row(row)
    assert result.record["image"].endswith(
        "sweb.eval.x86_64.astropy_1776_astropy-12907:latest"
    )
    assert result.record["eval_setup_script"]
    assert "SWE-bench official report" in result.record["eval_script"]
    assert "git checkout abc123" in result.record["root_pre_commands"]
    assert result.record["gold_patch"] == row["patch"]


@pytest.mark.parametrize("rerun_install", [False, True])
def test_eval_install_and_preparation_commands_are_opt_in(monkeypatch, rerun_install):
    """Like verl, disabling rerun skips both install and eval_commands."""
    spec = {
        "test_cmd": "pytest -rA",
        "install": "echo install-package",
        "eval_commands": ["echo prepare-environment"],
    }
    monkeypatch.setitem(
        swe_bench_raw.MAP_REPO_VERSION_TO_SPECS_PY["astropy/astropy"], "4.3", spec
    )
    script = swe_bench_raw.build_raw_eval_script(
        _raw_row(), **({"rerun_install": True} if rerun_install else {})
    )
    encoded = script.split('base64.b64decode("', 1)[1].split('"', 1)[0]
    payload = json.loads(zlib.decompress(base64.b64decode(encoded)))
    commands = payload["test_script"]
    assert ("echo install-package" in commands) is rerun_install
    assert ("echo prepare-environment" in commands) is rerun_install
    assert "conda activate testbed" in commands
    assert "pytest -rA tests/test_a.py" in commands


def test_codeagent_prepared_schema_keeps_legacy_output_exactly():
    """The whole normalized record and both scripts stay byte-identical."""
    instance = _raw_row(test_cmd=["pytest -rA tests/test_a.py"])
    instance["gold_patch"] = instance.pop("patch")
    instance["image"] = "registry.example/task:latest"
    row = {
        "data_source": "swe_bench",
        "prompt": [{"role": "user", "content": "stub"}],
        "extra_info": {"instance": instance, "image": instance["image"]},
    }
    assert not swe_bench_raw.matches(row)
    assert _normalize_swe_row(row) == swe_bench.normalize(row)


def test_prepared_flat_and_ma_rows_do_not_enter_raw_path():
    """Already prepared flat rows and MA tasks retain their original adapter."""
    assert not swe_bench_raw.matches(_raw_row(eval_script="existing evaluator"))
    assert not swe_bench_raw.matches(_raw_row(test_cmd="pytest tests/test_a.py"))
    ma = {
        "data_source": "princeton-nlp/SWE-bench_Verified",
        "extra_info": {
            "tools_kwargs": {
                "task": {
                    "name": "swe_bench",
                    "metadata": _raw_row(),
                }
            }
        },
    }
    assert not swe_bench_raw.matches(ma)
    assert _normalize_swe_row(ma) == swe_bench.normalize(ma)


def test_official_directives_filter_non_tests_and_convert_django_modules():
    """Test directives follow the upstream per-framework transformation."""
    patch = (
        "diff --git a/tests/foo/test_a.py b/tests/foo/test_a.py\n"
        "diff --git a/tests/fixtures/example.json b/tests/fixtures/example.json\n"
    )
    assert swe_bench_raw._test_directives("django/django", patch) == ["foo.test_a"]


@pytest.mark.parametrize(
    "status,resolved",
    [
        ("PASSED", True),
        ("XFAIL", True),
        ("FAILED", False),
        ("ERROR", False),
        (None, False),
    ],
)
def test_official_grading_required_test_states(status, resolved):
    """Missing required tests and failure states cannot be inferred as passing."""
    actual = {"keep": "PASSED"}
    if status is not None:
        actual["fix"] = status
    report = get_eval_tests_report(
        actual,
        {"FAIL_TO_PASS": ["fix"], "PASS_TO_PASS": ["keep"]},
        eval_type=EvalType.PASS_AND_FAIL,
    )
    assert (get_resolution_status(report) == "RESOLVED_FULL") is resolved


@pytest.mark.parametrize(
    "repo,log,expected",
    [
        (
            "django/django",
            "test_fix (foo.Tests) ... ok\n",
            {"test_fix (foo.Tests)": "PASSED"},
        ),
        ("sympy/sympy", "test_fix ok\n", {"test_fix": "PASSED"}),
        (
            "psf/requests",
            "PASSED tests/test_a.py::test_fix[/root/foo]\n",
            {"tests/test_a.py::test_fix[/foo]": "PASSED"},
        ),
        (
            "astropy/astropy",
            "PASSED tests/test_a.py::test_fix\nXFAIL tests/test_a.py::test_keep\n",
            {
                "tests/test_a.py::test_fix": "PASSED",
                "tests/test_a.py::test_keep": "XFAIL",
            },
        ),
    ],
)
def test_repo_parser_reconstructs_official_test_ids(repo, log, expected):
    """Exercise framework-specific IDs instead of a single generic parser."""
    assert MAP_REPO_TO_PARSER[repo](log) == expected


@pytest.mark.parametrize(
    "log,test_rc,resolved",
    [
        (
            "PASSED tests/test_a.py::test_fix\nPASSED tests/test_a.py::test_keep\nFAILED tests/test_a.py::unrelated\n",
            1,
            True,
        ),
        ("PASSED tests/test_a.py::test_keep\n", 0, False),
        (
            "FAILED tests/test_a.py::test_fix\nPASSED tests/test_a.py::test_keep\n",
            1,
            False,
        ),
    ],
)
def test_self_contained_script_uses_resolved_not_test_exit_code(
    tmp_path, log, test_rc, resolved
):
    """Run the generated evaluator with no swebench package or sandbox SDK."""
    script = swe_bench_raw.build_raw_eval_script(_raw_row())
    encoded = script.split('base64.b64decode("', 1)[1].split('"', 1)[0]
    payload = json.loads(zlib.decompress(base64.b64decode(encoded)))
    payload["workdir"] = str(tmp_path)
    payload["artifact_dir"] = str(tmp_path)
    payload["test_script"] = (
        "printf '%s\\n' '>>>>> Start Test Output'\n"
        + "printf '%s' "
        + __import__("shlex").quote(log)
        + "\nprintf '%s\\n' '>>>>> End Test Output'\n"
        + f"exit {test_rc}\n"
    )
    replacement = base64.b64encode(zlib.compress(json.dumps(payload).encode())).decode()
    script = script.replace(encoded, replacement)
    (tmp_path / "aweagent.patch").write_text("model patch", encoding="utf-8")
    result = subprocess.run(["bash", "-c", script], capture_output=True, text=True)
    assert result.returncode == (0 if resolved else 1), result.stdout + result.stderr
    report = json.loads((tmp_path / "aweagent-swebench-report.json").read_text())
    assert report["resolved"] is resolved
    assert report["test_exit_code"] == test_rc
