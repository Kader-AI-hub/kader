"""The Python examples in the docs match the code.

Nothing is executed except the ``kader`` imports: every example must be valid
Python, import names that exist, and call Kader's classes and functions with
arguments that they take.
"""

from __future__ import annotations

import ast
import inspect
import re
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
PAGES = [
    ROOT / "README.md",
    ROOT / "kader" / "README.md",
    *sorted((ROOT / "docs").rglob("*.md")),
]
_BLOCK = re.compile(r"^( *)```python\n(.*?)^\1```", re.DOTALL | re.MULTILINE)


def _examples():
    """Yield each example with the page and line it starts at."""
    for page in PAGES:
        text = page.read_text(encoding="utf-8")
        for match in _BLOCK.finditer(text):
            line = text.count("\n", 0, match.start()) + 1
            name = f"{page.relative_to(ROOT).as_posix()}:{line}"
            yield pytest.param(textwrap.dedent(match[2]), id=name)


def _call_problem(call: ast.Call, target) -> str | None:
    """Say why *target* cannot be called like this, or return ``None``."""
    if any(isinstance(arg, ast.Starred) for arg in call.args):
        return None
    if any(keyword.arg is None for keyword in call.keywords):
        return None
    try:
        signature = inspect.signature(target)
    except (TypeError, ValueError):
        return None
    try:
        signature.bind(*call.args, **{k.arg: k.value for k in call.keywords})
    except TypeError as error:
        return f"{ast.unparse(call.func)}: {error}"
    return None


def _problems(code: str) -> list[str]:
    """Return what does not match between an example and the code."""
    tree = ast.parse(code)
    names: dict[str, object] = {}
    found = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        statement = ast.unparse(node)
        if re.match(r"(from|import) kader\b", statement):
            try:
                exec(statement, names)
            except ImportError as error:
                found.append(f"{statement}: {error}")
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            target = names.get(node.func.id)
            if target is not None and (problem := _call_problem(node, target)):
                found.append(problem)
    return found


@pytest.mark.parametrize("code", _examples())
def test_example_matches_the_code(code):
    """A reader can copy the example without an import or argument error."""
    assert _problems(code) == []


@pytest.mark.parametrize(
    "code, problem",
    [
        ("from kader.tools import NoSuchTool", "cannot import name"),
        ("from kader.tools import GrepTool\nGrepTool(nope=1)", "nope"),
        ("from kader.tools import AgentTool\nAgentTool()", "name"),
    ],
)
def test_the_check_finds_mistakes(code, problem):
    """The check itself fails on each kind of mistake."""
    [found] = _problems(code)
    assert problem in found
