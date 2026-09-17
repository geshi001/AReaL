"""Log parsers for Multi-SWE-bench Go repositories.

1:1 ports of ``multi_swe_bench.harness.repos.golang.{cli,grpc,zeromicro}.parse_log``.
Returns ``{test_name: status}`` maps using the same status strings as the
SWE-rebench vendored ``TestStatus`` enum (``PASSED`` / ``FAILED`` / ``SKIPPED``).

Two named parsers are exposed:

* ``mswebench_go_cli`` — keep the full test name (``cli/cli``).
* ``mswebench_go_sub`` — truncate at the last ``/`` so table-driven subtests
  collapse to their parent (``grpc/grpc-go``, ``zeromicro/go-zero``).
"""

from __future__ import annotations

import re
from collections.abc import Callable

from ._swe_rebench_log_parsers import TestStatus

_RE_PASS = [re.compile(r"--- PASS: (\S+)")]
_RE_FAIL = [
    re.compile(r"--- FAIL: (\S+)"),
    re.compile(r"FAIL:?\s?(.+?)\s"),
]
_RE_SKIP = [re.compile(r"--- SKIP: (\S+)")]


def _identity(test_name: str) -> str:
    return test_name


def _parent_of_subtest(test_name: str) -> str:
    """Collapse ``TestFoo/sub`` → ``TestFoo`` (matches grpc-go / go-zero harness)."""
    index = test_name.rfind("/")
    if index == -1:
        return test_name
    return test_name[:index]


def _parse_go_log(
    test_log: str,
    *,
    get_base_name: Callable[[str], str],
) -> dict[str, str]:
    """Port of Multi-SWE-bench Go ``parse_log`` with a pluggable name normaliser."""
    passed_tests: set[str] = set()
    failed_tests: set[str] = set()
    skipped_tests: set[str] = set()

    for line in test_log.splitlines():
        line = line.strip()
        if not line:
            continue

        for re_pass in _RE_PASS:
            match = re_pass.match(line)
            if match:
                test_name = match.group(1)
                if test_name in failed_tests:
                    continue
                if test_name in skipped_tests:
                    skipped_tests.remove(test_name)
                passed_tests.add(get_base_name(test_name))

        for re_fail in _RE_FAIL:
            match = re_fail.match(line)
            if match:
                test_name = match.group(1)
                if test_name in passed_tests:
                    passed_tests.remove(test_name)
                if test_name in skipped_tests:
                    skipped_tests.remove(test_name)
                failed_tests.add(get_base_name(test_name))

        for re_skip in _RE_SKIP:
            match = re_skip.match(line)
            if match:
                test_name = match.group(1)
                if test_name in passed_tests:
                    continue
                if test_name not in failed_tests:
                    continue
                skipped_tests.add(get_base_name(test_name))

    status_map: dict[str, str] = {}
    for name in passed_tests:
        status_map[name] = TestStatus.PASSED.value
    for name in failed_tests:
        status_map[name] = TestStatus.FAILED.value
    for name in skipped_tests:
        status_map[name] = TestStatus.SKIPPED.value
    return status_map


def parse_log_mswebench_go_cli(log: str) -> dict[str, str]:
    """Parser for ``cli/cli`` (identity test names)."""
    return _parse_go_log(log, get_base_name=_identity)


def parse_log_mswebench_go_sub(log: str) -> dict[str, str]:
    """Parser for ``grpc/grpc-go`` and ``zeromicro/go-zero`` (collapse subtests)."""
    return _parse_go_log(log, get_base_name=_parent_of_subtest)


NAME_TO_PARSER: dict[str, Callable[[str], dict[str, str]]] = {
    "mswebench_go_cli": parse_log_mswebench_go_cli,
    "mswebench_go_sub": parse_log_mswebench_go_sub,
}


def get_parser(name: str) -> Callable[[str], dict[str, str]]:
    parser = NAME_TO_PARSER.get(name)
    if parser is None:
        raise ValueError(
            f"Unknown Multi-SWE-bench log parser: {name!r}. "
            f"Known: {sorted(NAME_TO_PARSER)}"
        )
    return parser


__all__ = [
    "NAME_TO_PARSER",
    "get_parser",
    "parse_log_mswebench_go_cli",
    "parse_log_mswebench_go_sub",
]
