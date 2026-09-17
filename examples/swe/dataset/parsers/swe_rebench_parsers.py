"""Public entry points for the vendored SWE-rebench log-parser registry.

The 65+ language/framework parsers (pytest, cargo, jq, maven, gradle,
jest, cpp, ocaml, …) live in :mod:`._swe_rebench_log_parsers` — a
self-contained copy of ``SWE-rebench-V2/lib/agent/log_parsers.py`` with
no external dependencies.  This wrapper exposes just the small surface
the adapter actually needs.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

from . import _swe_rebench_log_parsers as _log_parsers

# ---------------------------------------------------------------------------
# Backward-compatible pytest progress-column shim
# ---------------------------------------------------------------------------
#
# Modern pytest (``-vv``, default ``console_output_style=progress``) prints a
# right-aligned progress column after the status word::
#
#     path/to/test.py::test_case[params] PASSED  [  3%]
#
# The vendored ``parse_log_pytest*`` parsers only recognise a line whose first
# OR last whitespace-token is a bare status word (``PASSED``/``FAILED``/...).
# Because such lines end with ``[  3%]`` (not a status word), the parser misses
# every result -> spurious 0/28 gold failures on images that ship a newer
# pytest (e.g. the homemade swe_rebench images).
#
# Fix: strip *only* a trailing ``[ NN% ]`` progress column before parsing, and
# only for the pytest family. This is a strict superset of the old behaviour:
#   * Old logs (classic / instafail / xdist) never end a result line with
#     ``[ NN% ]`` -> the regex does not match -> those lines are byte-identical.
#   * The only lines this touches are ones ending in ``[ NN% ]``, which the old
#     ``endswith(status)`` branch already dropped; the ``startswith(status)``
#     branch ignores tokens past index 1, so its result is unchanged too.
# => results can only be *added*, never altered/removed. Other parsers
# (cargo/maven/jest/...) are untouched.
_PYTEST_PROGRESS_RE = re.compile(r"[ \t]*\[[ \t]*\d+%[ \t]*\][ \t]*$")

# pytest prints a `` <- <relative source> `` relocation annotation between the
# node id and the status word when a test item's file location differs from its
# collected node id (pytest-bdd scenarios, tests run from a foreign rootdir,
# synthetic F2P harness files, ...), e.g.::
#
#     tests/e2e/test_x_bdd.py::test_y <- ../../site-packages/pytest_bdd/scenario.py PASSED
#     ::test_reserved <- ../../tmp/harness.py PASSED
#
# It sits right before the status word, so after status extraction it clings to
# the end of the parsed node id and blocks the match against the dataset's
# expected name. Strip it. The annotation source path never contains spaces in
# practice, and old logs without ``<-`` are untouched (strict superset).
_PYTEST_RELOCATION_RE = re.compile(r"\s+<-\s+\S+$")

# pytest parsers that get the progress-column strip (a strict no-op on logs
# that do not carry a trailing ``[ NN% ]``). ``parse_log_pytest_v2`` gets the
# stronger space-safe reimplementation below instead.
_PYTEST_PROGRESS_ONLY = frozenset(
    {
        "parse_log_pytest",
        "parse_log_pytest_options",
    }
)

_PYTEST_STATUS_WORDS = frozenset(s.value for s in _log_parsers.TestStatus)
_PYTEST_CTRL_TRANSLATOR = str.maketrans("", "", "".join(chr(c) for c in range(1, 32)))


def _strip_pytest_progress(log: str) -> str:
    return "\n".join(_PYTEST_PROGRESS_RE.sub("", line) for line in log.split("\n"))


def _wrap_pytest_parser(
    parser: Callable[[str], dict[str, str]],
) -> Callable[[str], dict[str, str]]:
    def wrapped(log: str) -> dict[str, str]:
        return parser(_strip_pytest_progress(log))

    wrapped.__name__ = getattr(parser, "__name__", "wrapped")
    wrapped.__qualname__ = getattr(parser, "__qualname__", wrapped.__name__)
    wrapped.__doc__ = getattr(parser, "__doc__", None)
    wrapped.__wrapped__ = parser  # type: ignore[attr-defined]
    return wrapped


def parse_log_pytest_v2_compat(log: str) -> dict[str, str]:
    """Backward-compatible ``parse_log_pytest_v2`` for modern pytest output.

    Line-by-line mirror of the vendored ``parse_log_pytest_v2`` with two
    additive fixes, both scoped so old logs parse **identically**:

    1. Strip a trailing ``[ NN% ]`` progress column (``console_output_style=
       progress``). Old logs never end a result line with it, so this is a
       no-op there.
    2. In the "line ends with a status word" branch, take the test id as the
       **whole prefix** before that status word instead of ``line.split()[0]``,
       then drop any trailing ``<- <source>`` relocation annotation. pytest
       parametrisation embeds spaces in ids (e.g. ``...[ == 1.2.3-True]``) and
       pytest-bdd / foreign-rootdir items print ``node_id <- src`` before the
       status; ``split()[0]`` truncates the former and keeps the latter, so the
       id never matches the dataset's expected name. For plain ids (no spaces,
       no annotation) the prefix equals ``split()[0]``, so the result is
       unchanged.

    The "line starts with a status word" branch (pytest-instafail / xdist)
    keeps the vendored ``split()[1]`` behaviour verbatim.
    """
    test_status_map: dict[str, str] = {}
    for raw_line in log.split("\n"):
        line = re.sub(r"\[(\d+)m", "", raw_line)
        line = line.translate(_PYTEST_CTRL_TRANSLATOR)
        line = _PYTEST_PROGRESS_RE.sub("", line)

        first_word = line.split(" ", 1)[0] if line else ""
        if first_word in _PYTEST_STATUS_WORDS:
            # e.g. "PASSED path::test" (instafail). Verbatim vendored behaviour.
            if line.startswith(_log_parsers.TestStatus.FAILED.value):
                line = line.replace(" - ", " ")
            parts = line.split()
            if len(parts) >= 2:
                test_status_map[parts[1]] = parts[0]
            continue

        stripped = line.rstrip()
        for status in _PYTEST_STATUS_WORDS:
            if stripped.endswith(status):
                name = stripped[: -len(status)].rstrip()
                name = _PYTEST_RELOCATION_RE.sub("", name).rstrip()
                if name:
                    test_status_map[name] = status
                break
    return test_status_map


def _maybe_wrap(name: str, parser: Callable[[str], dict[str, str]]):
    if name == "parse_log_pytest_v2":
        return parse_log_pytest_v2_compat
    if name in _PYTEST_PROGRESS_ONLY:
        return _wrap_pytest_parser(parser)
    return parser


NAME_TO_PARSER: dict[str, Callable[[str], dict[str, str]]] = {
    name: _maybe_wrap(name, fn) for name, fn in _log_parsers.NAME_TO_PARSER.items()
}


def get_parser(name: str) -> Callable[[str], dict[str, str]]:
    """Return the parser registered under *name*.

    Falls back to ``getattr(_log_parsers, name)`` — mirroring
    ``SWE-rebench-V2/scripts/eval.py::get_parser`` so specs that
    reference helpers not in ``NAME_TO_PARSER`` still resolve.
    """
    parser = NAME_TO_PARSER.get(name)
    if parser is not None:
        return parser

    parser = getattr(_log_parsers, name, None)
    if parser is None:
        raise ValueError(f"Unknown SWE-rebench log parser: {name!r}")
    return _maybe_wrap(name, parser)


def parse_log(parser_name: str, log: str) -> dict[str, str]:
    """Parse *log* using the named parser; returns ``{test_name: status}``."""
    return get_parser(parser_name)(log)


# ---------------------------------------------------------------------------
# Test-name normalisation (mirrors SWE-rebench-V2/scripts/eval.py)
# ---------------------------------------------------------------------------

# Timing patterns some test runners embed in test names. Both actual (from
# log parsers) and expected names (from the dataset) are normalised so that
# per-run timing jitter does not cause spurious mismatches.
_TIMING_NORMALIZE_RES: list[re.Pattern[str]] = [
    # PHP/JUnit bracket style:  " [1.34 ms]" or "[123 ms]"
    re.compile(r"\s*\[\s*\d+(?:\.\d+)?\s*(?:ms|s)\s*\]\s*$", re.IGNORECASE),
    # Botan inline style:       " in 29.08 msec" or " in 1 sec"
    re.compile(r"\s+in\s+\d+(?:\.\d+)?\s+(?:msec|sec)\b", re.IGNORECASE),
    # Parenthesised duration:   " (1.234s)" or " (123ms)"
    re.compile(r"\s*\(\s*\d+(?:\.\d+)?\s*(?:ms|s)\s*\)\s*$", re.IGNORECASE),
]


def normalize_test_name(name: str) -> str:
    """Strip known timing suffixes/infix patterns from a test name."""
    for pattern in _TIMING_NORMALIZE_RES:
        name = pattern.sub("", name)
    return name.strip()


def normalize_test_names(names: Any) -> list[str]:
    """Normalise every item in *names* and drop falsy entries."""
    if not names:
        return []
    return [normalize_test_name(str(n)) for n in names if n]


__all__ = [
    "NAME_TO_PARSER",
    "get_parser",
    "parse_log",
    "normalize_test_name",
    "normalize_test_names",
]
