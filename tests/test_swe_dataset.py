import base64
import json
import re
import subprocess
import zlib

from datasets import Dataset

from examples.swe.dataset import (
    build_multi_swe_bench_eval_script,
    build_r2e_gym_eval_script,
    build_scaleswe_eval_script,
    build_scaleswe_eval_setup_script,
    build_swe_rebench_v2_eval_script,
    build_swebench_test_cmd_eval_script,
    build_swebench_test_cmd_eval_setup_script,
    get_swe_dataset,
)
from examples.swe.dataset._common import repository_setup_script


def _run(command, *, cwd):
    return subprocess.run(command, cwd=cwd, check=True, capture_output=True, text=True)


def _init_repo(tmp_path, value: int = 2):
    """Create a minimal committed Python repository for generated-script tests."""
    (tmp_path / "tests").mkdir()
    (tmp_path / "app.py").write_text(f"VALUE = {value}\n", encoding="utf-8")
    expected_test = (
        "from app import VALUE\n\ndef test_existing():\n    assert VALUE == 2\n"
    )
    test_path = tmp_path / "tests" / "test_existing.py"
    test_path.write_text(expected_test, encoding="utf-8")
    _run(["git", "init", "-q"], cwd=tmp_path)
    _run(["git", "add", "."], cwd=tmp_path)
    _run(
        [
            "git",
            "-c",
            "user.name=AReaL Test",
            "-c",
            "user.email=areal-test@example.com",
            "commit",
            "-qm",
            "initial",
        ],
        cwd=tmp_path,
    )
    return test_path, expected_test


def _run_setup_and_eval(tmp_path, *, setup_script: str, eval_script: str):
    setup_path = tmp_path / "eval_setup.sh"
    setup_path.write_text(setup_script, encoding="utf-8")
    _run(["bash", str(setup_path)], cwd=tmp_path)
    eval_path = tmp_path / "eval.sh"
    eval_path.write_text(eval_script, encoding="utf-8")
    return subprocess.run(
        ["bash", str(eval_path)],
        cwd=tmp_path,
        check=False,
        capture_output=True,
        text=True,
    )


def test_repository_setup_script_matches_verl_preparation_order(tmp_path):
    """Checkout/setup run before all future Git refs are rewritten to the base."""
    _init_repo(tmp_path)
    base_commit = _run(["git", "rev-parse", "HEAD"], cwd=tmp_path).stdout.strip()
    (tmp_path / "app.py").write_text("VALUE = 3\n", encoding="utf-8")
    _run(["git", "add", "app.py"], cwd=tmp_path)
    _run(
        [
            "git",
            "-c",
            "user.name=AReaL Test",
            "-c",
            "user.email=areal-test@example.com",
            "commit",
            "-qm",
            "future",
        ],
        cwd=tmp_path,
    )
    _run(["git", "branch", "future"], cwd=tmp_path)
    script = repository_setup_script(
        str(tmp_path),
        base_commit=base_commit,
        setup_commands="echo prepared > setup.marker",
    )

    _run(["bash", "-c", script], cwd=tmp_path)

    assert (
        _run(["git", "rev-parse", "HEAD"], cwd=tmp_path).stdout.strip() == base_commit
    )
    assert (
        _run(["git", "rev-parse", "refs/heads/future"], cwd=tmp_path).stdout.strip()
        == base_commit
    )
    assert (tmp_path / "setup.marker").read_text(encoding="utf-8") == "prepared\n"


def _scaleswe_row(**overrides):
    row = {
        "instance_id": "owner_repo_pr1",
        "problem_statement": "Fix VALUE.",
        "image_url": "aweaiteam/scaleswe:owner_repo_pr1",
        "workdir": "/workspace/repo",
        "f2p_patch": "",
        "f2p_script": (
            "from app import VALUE\n\ndef test_fail_to_pass():\n    assert VALUE == 2\n"
        ),
        "FAIL_TO_PASS": '["test_fail_to_pass.py::test_fail_to_pass"]',
        "PASS_TO_PASS": ["tests/test_existing.py::test_existing"],
    }
    row.update(overrides)
    return row


def _verified_parquet_row(**instance_overrides):
    instance = {
        "instance_id": "astropy__astropy-7336",
        "problem_statement": "Fix nested compound-model separability.",
        "eval_script": "#!/bin/bash\npytest -q astropy/modeling/tests/test_separable.py\n",
        "FAIL_TO_PASS": '["astropy/modeling/tests/test_separable.py"]',
        "PASS_TO_PASS": "[]",
        "repo": "astropy/astropy",
    }
    instance.update(instance_overrides)
    return {
        "data_source": "SWE-bench_Verified",
        "prompt": [
            {
                "role": "user",
                "content": instance["problem_statement"],
            }
        ],
        "extra_info": {
            "image": (
                "kweecr01-w0mvk3.swr.cn-southwest-204-dev.myhuaweicloud.com/"
                "swebench_verified/swebench/"
                "sweb.eval.x86_64.astropy_1776_astropy-7336:latest"
            ),
            "instance": instance,
            "split": "train",
            "task_type": "swebench",
        },
        "raw_prompt": instance["problem_statement"],
        "agent_name": "opencode",
    }


def _verified_test_cmd_parquet_row(**instance_overrides):
    test_patch = """diff --git a/tests/test_from_patch.py b/tests/test_from_patch.py
new file mode 100644
index 0000000..78fc963
--- /dev/null
+++ b/tests/test_from_patch.py
@@ -0,0 +1,4 @@
+from app import VALUE
+
+def test_from_patch():
+    assert VALUE == 2
"""
    instance = {
        "instance_id": "astropy__astropy-12907",
        "problem_statement": "Fix nested compound-model separability.",
        "test_patch": test_patch,
        "test_cmd": ["python -m pytest -q tests/test_from_patch.py"],
        "fail_to_pass": ["tests/test_from_patch.py::test_from_patch"],
        "pass_to_pass": [],
        "gold_patch": "diff --git a/app.py b/app.py\n",
        "repo": "example/project",
        "workdir": "/testbed",
    }
    instance.update(instance_overrides)
    return {
        "data_source": "swe_bench",
        "prompt": [
            {
                "role": "user",
                "content": instance["problem_statement"],
            }
        ],
        "extra_info": {
            "image": (
                "kweecr01-w0mvk3.swr.cn-southwest-204-dev.myhuaweicloud.com/"
                "swebench_verified/swebench/"
                "sweb.eval.x86_64.astropy_1776_astropy-12907:latest"
            ),
            "instance": instance,
            "split": "test",
            "dataset_id": "swe_bench",
        },
        "agent_name": "mini_swe_agent",
    }


def _r2e_gym_parquet_row(**instance_overrides):
    expected = {"TestExample.test_fix": "PASSED"}
    parsed_commit = {
        "file_diffs": [
            {
                "header": {"file": {"path": path}},
                "index_line": {
                    "old_commit_hash": "1111111",
                    "new_commit_hash": "2222222",
                    "mode": "100644",
                },
                "minus_file": {"path": f"a/{path}"},
                "plus_file": {"path": f"b/{path}"},
                "hunks": [
                    {
                        "descriptor": {
                            "old_range": {"start": 1, "length": 1},
                            "new_range": {"start": 1, "length": 1},
                            "section": "",
                        },
                        "line_group": {
                            "all_lines": [
                                {"type": "deleted", "content": "OLD = 1"},
                                {"type": "added", "content": replacement},
                            ]
                        },
                    }
                ],
            }
            for path, replacement in (
                ("module.py", "NEW = 2"),
                ("tests/test_module.py", "assert True"),
                ("README.md", "ignored"),
            )
        ]
    }
    instance = {
        "commit_hash": "1234567890abcdef",
        "docker_image": "owner/repo_final:1234567890abcdef",
        "execution_result_content": "large source-only field" * 100,
        "expected_output_json": json.dumps(expected),
        "instance_id": "owner__repo-12345678",
        "parsed_commit_content": json.dumps(parsed_commit),
        "problem_statement": "Fix the R2E issue.",
        "prompt": "Fix the R2E issue.",
        "repo_name": "repo",
    }
    instance.update(instance_overrides)
    return {
        "data_source": "r2e-gym-subset-1915",
        "prompt": [{"role": "user", "content": instance["problem_statement"]}],
        "extra_info": {
            "gt_patch": "diff --git a/module.py b/module.py\n",
            "image": "registry.example.com/swe_rl/owner/repo_final:1234567890abcdef",
            "instance": instance,
            "split": "train",
        },
        "raw_prompt": instance["problem_statement"],
        "agent_name": "mini_swe_agent",
    }


def _swe_rebench_v2_row(**overrides):
    row = {
        "instance_id": "cli__cli-1234",
        "repo": "cli/cli",
        "base_commit": "abc123",
        "problem_statement": "Fix the Go command behavior.",
        "patch": "diff --git a/main.go b/main.go\n",
        "test_patch": "diff --git a/main_test.go b/main_test.go\n",
        "image_name": ("docker.io/swebench/sweb.eval.x86_64.cli_1776_cli-1234:latest"),
        "language": "go",
        "FAIL_TO_PASS": ["TestFix"],
        "PASS_TO_PASS": ["TestExisting"],
        "install_config": {
            "test_cmd": ["go test ./..."],
            "log_parser": "parse_log_gotest",
        },
    }
    row.update(overrides)
    return row


def _multi_swe_bench_row(**overrides):
    row = {
        "org": "cli",
        "repo": "cli",
        "number": 10388,
        "base": {"sha": "abc123"},
        "title": "PR title",
        "body": "PR body",
        "resolved_issues": [
            {"number": 1, "title": "Issue title", "body": "Issue body"}
        ],
        "fix_patch": "diff --git a/main.go b/main.go\n",
        "test_patch": "diff --git a/main_test.go b/main_test.go\n",
        "fixed_tests": {
            "TestFix": {"test": "FAIL", "fix": "PASS"},
            "TestNew": {"test": "NONE", "fix": "PASS"},
        },
        "p2p_tests": {"TestExisting": {"test": "PASS", "fix": "PASS"}},
    }
    row.update(overrides)
    return row


def test_get_swe_dataset_scaleswe_row_adds_eval_script(tmp_path):
    """Public Scale-SWE rows receive a self-contained evaluation script."""
    dataset_path = tmp_path / "scaleswe.jsonl"
    row = _scaleswe_row(
        parent_commit="abc123",
        pre_commands="echo prepare-scale-swe",
    )
    dataset_path.write_text(
        json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    dataset = get_swe_dataset(str(dataset_path), min_items=1)

    assert len(dataset) == 1
    assert dataset[0]["eval_script"].startswith("#!/usr/bin/env bash")
    assert "PY_AWEAGENT_SCALESWE" in dataset[0]["eval_script"]
    assert "PY_AWEAGENT_SCALESWE_SETUP" in dataset[0]["eval_setup_script"]
    assert "git checkout" not in dataset[0]["eval_script"]
    assert '["git", "checkout"' in dataset[0]["eval_setup_script"]
    assert dataset[0]["image"] == (
        "kweecr01-w0mvk3.swr.cn-southwest-204-dev.myhuaweicloud.com/"
        "scaleswe/aweaiteam/scaleswe:owner_repo_pr1"
    )
    preparation = dataset[0]["root_pre_commands"]
    assert preparation.index("git checkout abc123") < preparation.index(
        "echo prepare-scale-swe"
    )
    assert preparation.index("echo prepare-scale-swe") < preparation.index(
        "git for-each-ref"
    )
    assert dataset[0]["pre_commands"] == ""


def test_get_swe_dataset_non_public_image_url_is_preserved(tmp_path):
    """Already-routable or unrelated image URLs are not rewritten."""
    image_url = "registry.example.com/custom/swe:owner_repo_pr1"
    dataset_path = tmp_path / "custom-image.jsonl"
    dataset_path.write_text(
        json.dumps(_scaleswe_row(image_url=image_url)) + "\n", encoding="utf-8"
    )

    dataset = get_swe_dataset(str(dataset_path), min_items=1)

    assert dataset[0]["image"] == image_url


def test_get_swe_dataset_existing_eval_script_is_preserved(tmp_path):
    """Pre-enriched datasets retain their original evaluation script."""
    dataset_path = tmp_path / "enriched.jsonl"
    dataset_path.write_text(
        json.dumps(_scaleswe_row(eval_script="custom evaluator")) + "\n",
        encoding="utf-8",
    )

    dataset = get_swe_dataset(str(dataset_path), min_items=1)

    assert dataset[0]["eval_script"] == "custom evaluator"


def test_get_swe_dataset_verified_parquet_promotes_nested_instance(tmp_path):
    """Verified Parquet task fields and image are promoted for the workflow."""
    dataset_path = tmp_path / "swebench-verified.parquet"
    row = _verified_parquet_row()
    Dataset.from_list([row]).to_parquet(str(dataset_path))

    dataset = get_swe_dataset(str(dataset_path), min_items=1)

    assert len(dataset) == 1
    assert dataset[0]["instance_id"] == "astropy__astropy-7336"
    assert dataset[0]["problem_statement"] == row["raw_prompt"]
    assert dataset[0]["eval_script"] == row["extra_info"]["instance"]["eval_script"]
    assert dataset[0]["image"] == row["extra_info"]["image"]
    assert dataset[0]["dataset_id"] == "swe_bench"
    assert "git reset --hard HEAD" in dataset[0]["root_pre_commands"]
    assert "git reflog expire --expire=now --all" in dataset[0]["root_pre_commands"]


def test_get_swe_dataset_verified_parquet_preserves_flat_overrides(tmp_path):
    """Explicit flat task fields take precedence over nested metadata."""
    dataset_path = tmp_path / "swebench-verified-flat.parquet"
    row = _verified_parquet_row()
    row.update(
        {
            "instance_id": "flat__task-1",
            "problem_statement": "Use the flat problem.",
            "eval_script": "#!/bin/bash\nexit 0\n",
            "image": "registry.example.com/flat:latest",
        }
    )
    Dataset.from_list([row]).to_parquet(str(dataset_path))

    dataset = get_swe_dataset(str(dataset_path), min_items=1)

    assert dataset[0]["instance_id"] == "flat__task-1"
    assert dataset[0]["problem_statement"] == "Use the flat problem."
    assert dataset[0]["eval_script"] == "#!/bin/bash\nexit 0\n"
    assert dataset[0]["image"] == "registry.example.com/flat:latest"


def test_get_swe_dataset_builds_missing_verified_image_and_accepts_uppercase_tests(
    tmp_path,
):
    """Raw-style prepared rows use verl's mirrored image naming convention."""
    row = dict(_verified_test_cmd_parquet_row()["extra_info"]["instance"])
    row["data_source"] = "swe_bench"
    row["FAIL_TO_PASS"] = row.pop("fail_to_pass")
    row["PASS_TO_PASS"] = row.pop("pass_to_pass")
    dataset_path = tmp_path / "swebench-flat.jsonl"
    dataset_path.write_text(json.dumps(row) + "\n", encoding="utf-8")

    dataset = get_swe_dataset(str(dataset_path), min_items=1)

    assert dataset[0]["image"] == (
        "kweecr01-w0mvk3.swr.cn-southwest-204-dev.myhuaweicloud.com/"
        "swebench_verified/swebench/"
        "sweb.eval.x86_64.astropy_1776_astropy-12907:latest"
    )


def test_get_swe_dataset_r2e_gym_normalizes_and_prunes_source_payload(tmp_path):
    """R2E-Gym receives its image verifier protocol without carrying raw logs."""
    dataset_path = tmp_path / "r2e-gym.parquet"
    row = _r2e_gym_parquet_row()
    Dataset.from_list([row]).to_parquet(str(dataset_path))

    dataset = get_swe_dataset(str(dataset_path), min_items=1)
    record = dataset[0]

    assert record["dataset_id"] == "r2e_gym"
    assert record["instance_id"] == "repo__1234567890ab"
    assert record["problem_statement"] == "Fix the R2E issue."
    assert record["image"] == row["extra_info"]["image"]
    assert record["workdir"] == "/testbed"
    assert record["repo"] == "namanjain12/repo"
    assert record["patch_exclude_paths"] == [
        "run_tests.sh",
        "install.sh",
        "r2e_tests",
    ]
    assert (
        "rm -f /testbed/run_tests.sh /testbed/install.sh" in record["eval_setup_script"]
    )
    assert "test -f /root/run_tests.sh" in record["eval_setup_script"]
    assert "PY_AWEAGENT_R2E_GYM" in record["eval_script"]
    assert "timeout --signal=TERM --kill-after=10s 300s" in record["eval_script"]
    assert "mv /testbed/install.sh /root/install.sh" in record["root_pre_commands"]
    assert "git reflog expire --expire=now --all" in record["root_pre_commands"]
    assert "diff --git a/module.py b/module.py" in record["gold_patch"]
    assert (
        "diff --git a/tests/test_module.py b/tests/test_module.py"
        in record["gold_patch"]
    )
    assert "README.md" not in record["gold_patch"]
    assert "extra_info" not in record
    assert "execution_result_content" not in record
    assert "parsed_commit_content" not in record


def test_r2e_gym_eval_script_embeds_expected_status_map():
    """The generated evaluator carries exactly the UnifiedEvaluator oracle."""
    instance = _r2e_gym_parquet_row()["extra_info"]["instance"]

    script = build_r2e_gym_eval_script(instance)

    encoded = re.search(r'b64decode\("([^"]+)"\)', script)
    assert encoded is not None
    payload = json.loads(zlib.decompress(base64.b64decode(encoded.group(1))))
    assert payload["expected_output"] == {"TestExample.test_fix": "PASSED"}


def test_r2e_gym_eval_script_falls_back_to_image_oracle_file():
    """UnifiedEvaluator's expected-test file fallback remains available."""
    instance = _r2e_gym_parquet_row(expected_output_json="")["extra_info"]["instance"]

    script = build_r2e_gym_eval_script(instance)

    encoded = re.search(r'b64decode\("([^"]+)"\)', script)
    assert encoded is not None
    payload = json.loads(zlib.decompress(base64.b64decode(encoded.group(1))))
    assert payload["expected_output"] is None
    assert "/root/expected_test_output.json" in script
    assert "/testbed/expected_test_output.json" in script


def test_get_swe_dataset_verified_test_cmd_parquet_adds_eval_script(tmp_path):
    """Prepared Verified rows receive a test-patch/test-command evaluator."""
    dataset_path = tmp_path / "swebench-verified-481.parquet"
    row = _verified_test_cmd_parquet_row()
    Dataset.from_list([row]).to_parquet(str(dataset_path))

    dataset = get_swe_dataset(str(dataset_path), min_items=1)

    assert len(dataset) == 1
    assert dataset[0]["instance_id"] == "astropy__astropy-12907"
    assert dataset[0]["workdir"] == "/testbed"
    assert dataset[0]["image"] == row["extra_info"]["image"]
    assert dataset[0]["eval_script"].startswith("#!/usr/bin/env bash")
    assert "PY_AWEAGENT_SWEBENCH" in dataset[0]["eval_script"]
    assert "PY_AWEAGENT_SWEBENCH_SETUP" in dataset[0]["eval_setup_script"]
    assert "git apply" not in dataset[0]["eval_script"]
    assert '["git", "apply"' in dataset[0]["eval_setup_script"]
    assert "source /opt/miniconda3/bin/activate" in dataset[0]["eval_script"]
    assert "conda activate testbed" in dataset[0]["eval_script"]
    assert "capture_output" not in dataset[0]["eval_script"]
    assert "text=True" not in dataset[0]["eval_script"]


def test_swebench_test_cmd_eval_script_skips_implicit_reinstall():
    """Prepared Verified grading matches verl's rerun_install=False default."""
    row = _verified_test_cmd_parquet_row(repo="astropy/astropy")

    script = build_swebench_test_cmd_eval_script(row["extra_info"]["instance"])

    encoded = re.search(r'b64decode\("([^"]+)"\)', script)
    assert encoded is not None
    payload = json.loads(zlib.decompress(base64.b64decode(encoded.group(1))))
    assert payload["install_command"] == ""


def test_swebench_test_cmd_eval_script_preserves_explicit_install_command():
    """Prepared datasets may opt into an explicit installation command."""
    row = _verified_test_cmd_parquet_row(
        install_command="python -m pip install -e .[test] --verbose"
    )

    script = build_swebench_test_cmd_eval_script(row["extra_info"]["instance"])

    encoded = re.search(r'b64decode\("([^"]+)"\)', script)
    assert encoded is not None
    payload = json.loads(zlib.decompress(base64.b64decode(encoded.group(1))))
    assert payload["install_command"] == "python -m pip install -e .[test] --verbose"


def test_swebench_test_cmd_eval_script_applies_test_patch_and_passes(tmp_path):
    """Prepared Verified grading should install tests and run test_cmd."""
    _init_repo(tmp_path)
    row = _verified_test_cmd_parquet_row()["extra_info"]["instance"]

    result = _run_setup_and_eval(
        tmp_path,
        setup_script=build_swebench_test_cmd_eval_setup_script(row),
        eval_script=build_swebench_test_cmd_eval_script(row),
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert (tmp_path / "tests" / "test_from_patch.py").exists()


def test_swebench_test_cmd_eval_script_restores_non_ascii_test_path(tmp_path):
    """Prepared Verified grading safely restores Git-quoted non-ASCII paths."""
    _init_repo(tmp_path)
    test_path = tmp_path / "tests" / "test_ümlaut.py"
    expected = "def test_unicode_path():\n    assert True\n"
    test_path.write_text(expected, encoding="utf-8")
    _run(["git", "add", str(test_path)], cwd=tmp_path)
    _run(
        [
            "git",
            "-c",
            "user.name=AReaL Test",
            "-c",
            "user.email=areal-test@example.com",
            "commit",
            "-qm",
            "add unicode test",
        ],
        cwd=tmp_path,
    )
    test_path.write_text(
        "def test_unicode_path():\n    assert False\n", encoding="utf-8"
    )
    row = _verified_test_cmd_parquet_row()["extra_info"]["instance"]
    result = _run_setup_and_eval(
        tmp_path,
        setup_script=build_swebench_test_cmd_eval_setup_script(row),
        eval_script=build_swebench_test_cmd_eval_script(row),
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert test_path.read_text(encoding="utf-8") == expected


def test_swebench_test_cmd_eval_script_failed_test_returns_nonzero(tmp_path):
    """Prepared Verified grading should reject a patch that does not fix tests."""
    _init_repo(tmp_path, value=1)
    row = _verified_test_cmd_parquet_row()["extra_info"]["instance"]
    result = _run_setup_and_eval(
        tmp_path,
        setup_script=build_swebench_test_cmd_eval_setup_script(row),
        eval_script=build_swebench_test_cmd_eval_script(row),
    )

    assert result.returncode != 0


def test_scaleswe_eval_script_restores_tests_and_passes_all_expected(tmp_path):
    """Generated grading restores tests and succeeds only after all tests pass."""
    test_path, expected_test = _init_repo(tmp_path)
    test_path.write_text("def test_existing():\n    assert False\n", encoding="utf-8")
    row = _scaleswe_row()
    result = _run_setup_and_eval(
        tmp_path,
        setup_script=build_scaleswe_eval_setup_script(row),
        eval_script=build_scaleswe_eval_script(row),
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "<pytest>true</pytest>" in result.stdout
    assert test_path.read_text(encoding="utf-8") == expected_test


def test_scaleswe_eval_script_failed_f2p_test_returns_nonzero(tmp_path):
    """Generated grading returns a failing exit code for an unresolved task."""
    _init_repo(tmp_path, value=1)
    row = _scaleswe_row()
    result = _run_setup_and_eval(
        tmp_path,
        setup_script=build_scaleswe_eval_setup_script(row),
        eval_script=build_scaleswe_eval_script(row),
    )

    assert result.returncode != 0
    assert "<pytest>false</pytest>" in result.stdout


def test_scaleswe_eval_script_applies_f2p_patch(tmp_path):
    """Generated grading applies developer-authored F2P test patches."""
    _init_repo(tmp_path)
    f2p_patch = """diff --git a/tests/test_from_patch.py b/tests/test_from_patch.py
new file mode 100644
index 0000000..78fc963
--- /dev/null
+++ b/tests/test_from_patch.py
@@ -0,0 +1,4 @@
+from app import VALUE
+
+def test_from_patch():
+    assert VALUE == 2
"""
    row = _scaleswe_row(
        f2p_patch=f2p_patch,
        f2p_script="",
        FAIL_TO_PASS='["tests/test_from_patch.py::test_from_patch"]',
    )
    result = _run_setup_and_eval(
        tmp_path,
        setup_script=build_scaleswe_eval_setup_script(row),
        eval_script=build_scaleswe_eval_script(row),
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "<pytest>true</pytest>" in result.stdout
    assert (tmp_path / "tests" / "test_from_patch.py").exists()


def test_get_swe_dataset_normalizes_raw_swe_rebench_v2(tmp_path):
    dataset_path = tmp_path / "swe-rebench-v2.jsonl"
    dataset_path.write_text(json.dumps(_swe_rebench_v2_row()) + "\n", encoding="utf-8")

    record = get_swe_dataset(str(dataset_path), min_items=1)[0]

    assert record["dataset_id"] == "swe_rebench_v2"
    assert record["instance_id"] == "cli__cli-1234"
    assert record["repo"] == "cli/cli"
    assert record["workdir"] == "/cli"
    assert record["image"].startswith(
        "kweecr01-w0mvk3.swr.cn-southwest-204-dev.myhuaweicloud.com/"
        "swerebenchv2/docker.io/"
    )
    assert "git clean -fd -- '*.tar.gz' '*.tgz'" in record["root_pre_commands"]
    assert "PY_AWEAGENT_SWE_REBENCH_SETUP" in record["eval_setup_script"]
    assert "PY_AWEAGENT_SWE_REBENCH" in record["eval_script"]


def test_swe_rebench_v2_eval_script_uses_vendored_parser(tmp_path):
    script = build_swe_rebench_v2_eval_script(
        {
            "workdir": str(tmp_path),
            "test_cmd": [
                "printf '%s\\n' "
                "'--- PASS: TestFix (0.01s)' "
                "'--- PASS: TestExisting (0.01s)'"
            ],
            "log_parser": "parse_log_gotest",
            "fail_to_pass": ["TestFix"],
            "pass_to_pass": ["TestExisting"],
        }
    )
    script_path = tmp_path / "eval-rebench.sh"
    script_path.write_text(script, encoding="utf-8")

    result = subprocess.run(
        ["bash", str(script_path)],
        cwd=tmp_path,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "resolved=True" in result.stdout
    assert "reward=1.000000" in result.stdout
    assert "<AWEAGENT_REWARD>1</AWEAGENT_REWARD>" in result.stdout


def test_get_swe_dataset_accepts_prepared_swe_rebench_v2_parquet(tmp_path):
    raw = _swe_rebench_v2_row()
    prepared_instance = {
        "instance_id": raw["instance_id"],
        "dataset_id": "swe_rebench_v2",
        "repo": raw["repo"],
        "base_commit": raw["base_commit"],
        "problem_statement": raw["problem_statement"],
        "gold_patch": raw["patch"],
        "image": (
            "kweecr01-w0mvk3.swr.cn-southwest-204-dev.myhuaweicloud.com/"
            "swerebenchv2/docker.io/swebench/example:latest"
        ),
        "workdir": "/cli",
        "language": "go",
        "test_patch": raw["test_patch"],
        "test_cmd": ["go test ./..."],
        "log_parser": "parse_log_gotest",
        "fail_to_pass": ["TestFix"],
        "pass_to_pass": ["TestExisting"],
        "metadata": {"install_config": json.dumps(raw["install_config"])},
    }
    row = {
        "data_source": "swe_rebench_v2",
        "prompt": [{"role": "user", "content": raw["problem_statement"]}],
        "extra_info": {
            "image": prepared_instance["image"],
            "instance": prepared_instance,
        },
    }
    path = tmp_path / "swe-rebench-v2.parquet"
    Dataset.from_list([row]).to_parquet(str(path))

    record = get_swe_dataset(str(path), min_items=1)[0]

    assert record["instance_id"] == raw["instance_id"]
    assert record["image"] == prepared_instance["image"]
    assert record["eval_script"].startswith("#!/usr/bin/env bash")


def test_swe_rebench_v2_eval_script_reports_f2p_reward(tmp_path):
    script = build_swe_rebench_v2_eval_script(
        {
            "workdir": str(tmp_path),
            "test_cmd": [
                "printf '%s\\n' "
                "'--- PASS: TestF1 (0.01s)' "
                "'--- FAIL: TestF2 (0.01s)' "
                "'--- PASS: TestExisting (0.01s)'"
            ],
            "log_parser": "parse_log_gotest",
            "fail_to_pass": ["TestF1", "TestF2"],
            "pass_to_pass": ["TestExisting"],
            "reward_mode": "f2p",
            "p2p_gate": 1.0,
        }
    )
    script_path = tmp_path / "eval-rebench-f2p.sh"
    script_path.write_text(script, encoding="utf-8")

    result = subprocess.run(
        ["bash", str(script_path)],
        cwd=tmp_path,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode != 0
    assert "<AWEAGENT_REWARD>0.5</AWEAGENT_REWARD>" in result.stdout


def test_get_swe_dataset_normalizes_raw_multi_swe_bench(tmp_path):
    dataset_path = tmp_path / "multi-swe-bench.jsonl"
    dataset_path.write_text(json.dumps(_multi_swe_bench_row()) + "\n", encoding="utf-8")

    record = get_swe_dataset(str(dataset_path), min_items=1)[0]

    assert record["dataset_id"] == "multi_swe_bench"
    assert record["instance_id"] == "cli__cli-10388"
    assert record["repo"] == "cli/cli"
    assert record["workdir"] == "/home/cli"
    assert record["image"].endswith("/mswebench/cli_m_cli:pr-10388")
    assert "Issue #1: Issue title" in record["problem_statement"]
    assert "PY_AWEAGENT_MULTI_SWE_SETUP" in record["eval_setup_script"]
    assert "PY_AWEAGENT_MULTI_SWE" in record["eval_script"]


def test_multi_swe_bench_eval_script_grades_expected_subset(tmp_path):
    script = build_multi_swe_bench_eval_script(
        {
            "workdir": str(tmp_path),
            "test_cmd": [
                "printf '%s\\n' "
                "'--- PASS: TestFix (0.01s)' "
                "'--- PASS: TestExisting (0.01s)' "
                "'--- FAIL: TestUnrelated (0.01s)'"
            ],
            "fail_to_pass": ["TestFix"],
            "pass_to_pass": ["TestExisting"],
            "collapse_subtests": False,
        }
    )
    script_path = tmp_path / "eval-multi-swe.sh"
    script_path.write_text(script, encoding="utf-8")

    result = subprocess.run(
        ["bash", str(script_path)],
        cwd=tmp_path,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "resolved=True" in result.stdout


def test_get_swe_dataset_accepts_prepared_multi_swe_bench_parquet(tmp_path):
    prepared_instance = {
        "instance_id": "grpc__grpc-go-1",
        "dataset_id": "multi_swe_bench",
        "repo": "grpc/grpc-go",
        "base_commit": "deadbeef",
        "problem_statement": "Fix the grpc behavior.",
        "gold_patch": "diff --git a/x.go b/x.go\n",
        "image": (
            "kweecr01-w0mvk3.swr.cn-southwest-204-dev.myhuaweicloud.com/"
            "mswebench/grpc_m_grpc-go:pr-1"
        ),
        "workdir": "/home/grpc-go",
        "language": "go",
        "test_patch": "diff --git a/x_test.go b/x_test.go\n",
        "test_cmd": ["go test -v -count=1 ./..."],
        "log_parser": "mswebench_go_sub",
        "fail_to_pass": ["TestFix"],
        "pass_to_pass": ["TestExisting"],
        "metadata": {"repo_name": "grpc-go", "number": 1},
    }
    row = {
        "data_source": "multi_swe_bench",
        "prompt": [{"role": "user", "content": "short prompt"}],
        "extra_info": {
            "image": prepared_instance["image"],
            "instance": prepared_instance,
        },
    }
    path = tmp_path / "multi-swe-bench.parquet"
    Dataset.from_list([row]).to_parquet(str(path))

    record = get_swe_dataset(str(path), min_items=1)[0]

    assert record["instance_id"] == "grpc__grpc-go-1"
    assert record["repo"] == "grpc/grpc-go"
    assert record["workdir"] == "/home/grpc-go"
    assert record["eval_script"].startswith("#!/usr/bin/env bash")
