"""Separate environments for the packages of custom tools (uv is faked)."""

from __future__ import annotations

import os
import subprocess
import sys
from importlib.machinery import PathFinder
from pathlib import Path

import pytest

from kader.harness.tools import venv as venv_module
from kader.harness.tools.loader import ToolLoader
from kader.harness.tools.venv import (
    ToolVenv,
    ToolVenvError,
    clean_text,
    find_uv,
    read_requirements,
    requirements_file,
)

TOOL = """
{top}
from kader.tools.base import BaseTool, ToolCategory

class DemoTool(BaseTool[str]):
    def __init__(self):
        super().__init__(name="{name}", description="d", parameters=[],
                         category=ToolCategory.UTILITY)

    def execute(self, **kwargs):
        {body}

    async def aexecute(self, **kwargs):
        return self.execute(**kwargs)

    def get_interruption_message(self, **kwargs):
        return "demo"
"""


@pytest.fixture(autouse=True)
def clean_imports(monkeypatch):
    """Undo what a tools environment changes in this process."""
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(venv_module, "_active_paths", [])
    before = set(sys.modules)
    yield
    for name in set(sys.modules) - before:
        if name.startswith("demo_"):
            del sys.modules[name]


def _make_env(path: Path, version: str | None = None) -> None:
    env = ToolVenv(path)
    env.site_packages.mkdir(parents=True, exist_ok=True)
    env.python.parent.mkdir(parents=True, exist_ok=True)
    env.python.touch()
    version = version or ".".join(str(part) for part in sys.version_info[:3])
    (path / "pyvenv.cfg").write_text(f"home = x\nversion_info = {version}\n")


@pytest.fixture
def uv(monkeypatch) -> list[list[str]]:
    """
    Replace uv by a fake; returns its calls.

    ``uv pip install`` creates one importable package per requirement line,
    and fails for a requirement named ``demo_bad``.
    """
    calls: list[list[str]] = []

    def run(command, **kwargs):
        calls.append(command)
        if command[1] == "venv":
            _make_env(Path(command[-1]))
            return subprocess.CompletedProcess(command, 0, "", "")
        if "--dry-run" in command:
            packages = Path(command[command.index("--target") + 1])
            names = Path(command[-1]).read_text().split()
            if all((packages / name).exists() for name in names):
                return subprocess.CompletedProcess(
                    command, 0, "", "Checked 1 package in 7ms\nWould make no changes\n"
                )
            return subprocess.CompletedProcess(command, 1, "", "No solution found")
        env = Path(command[command.index("--python") + 1]).parent.parent
        for name in Path(command[-1]).read_text().split():
            if name == "demo_bad":
                return subprocess.CompletedProcess(command, 1, "", "no such package")
            if not (ToolVenv(env).site_packages / name).exists():
                _add_package(env, name, f"VALUE = '{name}'")
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(venv_module.shutil, "which", lambda name: "uv")
    monkeypatch.setattr(venv_module.subprocess, "run", run)
    return calls


def _add_tool(
    tools: Path, name: str, top: str = "", body: str = "return 'ok'", reqs: str = ""
) -> None:
    tool_dir = tools / name
    tool_dir.mkdir(parents=True)
    (tool_dir / "__init__.py").write_text(TOOL.format(name=name, top=top, body=body))
    if reqs:
        (tool_dir / "requirements.txt").write_text(reqs)


def _add_package(env: Path, name: str, content: str) -> None:
    package = ToolVenv(env).site_packages / name
    package.mkdir(parents=True)
    (package / "__init__.py").write_text(content)


# ── The environment ───────────────────────────────────────────────────


def test_created_once_with_kaders_python(uv, tmp_path):
    env = ToolVenv(tmp_path / "env")

    env.ensure()
    env.ensure()

    assert len(uv) == 1
    assert uv[0][uv[0].index("--python") + 1] == sys.executable
    assert "--clear" not in uv[0]


@pytest.mark.parametrize("problem", ["other python", "no executable", "bad config"])
def test_broken_environment_is_replaced(uv, tmp_path, problem):
    path = tmp_path / "env"
    _make_env(path, version="2.7.1" if problem == "other python" else None)
    if problem == "no executable":
        ToolVenv(path).python.unlink()
    if problem == "bad config":
        (path / "pyvenv.cfg").write_bytes(b"\xff\xfe nonsense")

    ToolVenv(path).ensure()

    assert "--clear" in uv[0]
    assert ToolVenv(path).is_usable()


def test_a_folder_that_is_not_an_environment_is_never_replaced(uv, tmp_path):
    path = tmp_path / "env"
    path.mkdir()
    (path / "notes.txt").write_text("mine")

    with pytest.raises(ToolVenvError, match="not a Python environment"):
        ToolVenv(path).ensure()

    assert uv == []
    assert (path / "notes.txt").read_text() == "mine"


def test_missing_uv_is_explained(monkeypatch, tmp_path):
    monkeypatch.setattr(venv_module.shutil, "which", lambda name: None)

    with pytest.raises(ToolVenvError, match="'uv', which was not found"):
        ToolVenv(tmp_path / "env").ensure()


@pytest.mark.parametrize(
    "outcome",
    [
        subprocess.CompletedProcess([], 2, "", "disk full"),
        OSError("disk full"),
        subprocess.TimeoutExpired("disk full", 1),
    ],
)
def test_uv_failure_is_explained(uv, monkeypatch, tmp_path, outcome):
    def run(command, **kwargs):
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(venv_module.subprocess, "run", run)

    with pytest.raises(ToolVenvError, match="disk full"):
        ToolVenv(tmp_path / "env").ensure()


def test_paths_go_last_with_the_newest_scope_first(tmp_path):
    kader_paths = list(sys.path)
    project, user = ToolVenv(tmp_path / "project"), ToolVenv(tmp_path / "user")

    project.activate()
    user.activate()
    assert sys.path == [
        *kader_paths,
        str(user.site_packages),
        str(project.site_packages),
    ]

    project.activate()
    assert sys.path == [
        *kader_paths,
        str(project.site_packages),
        str(user.site_packages),
    ]


@pytest.mark.parametrize("tool", ["t/demo/__init__.py", "t/demo.py"])
def test_requirements_belong_in_the_tools_directory(tool):
    assert requirements_file(Path(tool)) == Path("t/demo/requirements.txt")


def test_requirements_are_shown_in_full(tmp_path):
    path = tmp_path / "requirements.txt"
    path.write_bytes(
        b"\xef\xbb\xbf# comment\n\npandas[excel]>=2  # why\n"
        b"--index-url https://example.test/simple\nhidden\x1b[2K\n"
    )

    assert read_requirements(path) == [
        "pandas[excel]>=2  # why",
        "--index-url https://example.test/simple",
        "hidden?[2K",
    ]


# ── Loading tools ─────────────────────────────────────────────────────


def _loader(tools: Path, env: Path, approve=lambda name, packages: True, warn=None):
    return ToolLoader(
        tools_dirs=[tools],
        venv=ToolVenv(env),
        approve_install=approve,
        on_warning=warn,
    )


@pytest.mark.parametrize("when", ["load", "call"])
def test_tool_imports_a_package_from_its_environment(uv, tmp_path, when):
    env, tools = tmp_path / "env", tmp_path / "tools"
    line = "import demo_pkg"
    _add_tool(
        tools,
        "demo_tool",
        top=line if when == "load" else "",
        body=("" if when == "load" else f"{line}; ") + "return demo_pkg.VALUE",
        reqs="demo_pkg\n",
    )

    (tool_class,) = _loader(tools, env).list_tools()

    assert tool_class().execute() == "demo_pkg"


def test_kaders_own_packages_are_not_shadowed(uv, tmp_path):
    env, tools = tmp_path / "env", tmp_path / "tools"
    _make_env(env)
    _add_package(env, "loguru", "raise RuntimeError('wrong loguru')")
    _add_tool(tools, "demo_tool", reqs="loguru\n")
    _loader(tools, env).list_tools()

    # PathFinder searches sys.path itself, ignoring what is already imported.
    assert str(ToolVenv(env).site_packages) in sys.path
    assert not PathFinder.find_spec("loguru").origin.startswith(str(env))


def test_single_file_tool_cannot_declare_packages(uv, tmp_path):
    asked, warnings = [], []
    tools = tmp_path / "tools"
    tools.mkdir()
    (tools / "demo_tool.py").write_text(TOOL.format(name="d", top="", body="pass"))
    beside = tools / "demo_tool.requirements.txt"
    beside.write_text("demo_pkg\n")
    loader = _loader(
        tools, tmp_path / "env", lambda *args: asked.append(args), warnings.append
    )

    assert loader.list_tools() == []
    assert asked == uv == []
    assert len(warnings) == 1
    assert str(tools / "demo_tool" / "__init__.py") in warnings[0]
    assert str(tools / "demo_tool" / "requirements.txt") in warnings[0]


def test_single_file_tool_ignores_a_directorys_requirements(uv, tmp_path):
    tools = tmp_path / "tools"
    (tools / "demo_tool").mkdir(parents=True)
    (tools / "demo_tool" / "requirements.txt").write_text("demo_pkg\n")
    (tools / "demo_tool.py").write_text(TOOL.format(name="d", top="", body="pass"))

    assert len(_loader(tools, tmp_path / "env").list_tools()) == 1
    assert uv == []


def test_single_file_tool_is_told_to_move_when_a_package_is_missing(tmp_path):
    warnings = []
    top = "import demo_not_installed"
    (tmp_path / "demo_tool.py").write_text(TOOL.format(name="d", top=top, body="pass"))

    assert _loader(tmp_path, tmp_path / "env", warn=warnings.append).list_tools() == []
    assert "Move the tool to" in warnings[0]
    assert str(tmp_path / "demo_tool" / "requirements.txt") in warnings[0]


def test_tool_without_requirements_creates_nothing(uv, tmp_path):
    tools, before = tmp_path / "tools", list(sys.path)
    _add_tool(tools, "demo_tool")

    loader = ToolLoader(tools_dirs=[tools], venv=ToolVenv(tmp_path / "env"))

    assert len(loader.list_tools()) == 1
    assert uv == []
    assert sys.path == before
    assert not (tmp_path / "env").exists()


def test_without_uv_the_tool_is_skipped_unasked_and_others_load(monkeypatch, tmp_path):
    monkeypatch.setattr(venv_module.shutil, "which", lambda name: None)
    tools, warnings, asked = tmp_path / "tools", [], []
    _add_tool(tools, "demo_a", reqs="demo_pkg\n")
    _add_tool(tools, "demo_good")

    loader = _loader(
        tools, tmp_path / "env", lambda *args: asked.append(args), warnings.append
    )

    assert len(loader.list_tools()) == 1
    assert asked == []
    assert len(warnings) == 1
    assert "'demo_a'" in warnings[0] and "'uv'" in warnings[0]


def test_asks_once_then_remembers_until_the_requirements_change(uv, tmp_path):
    env, tools, asked = tmp_path / "env", tmp_path / "tools", []
    _add_tool(tools, "demo_tool", reqs="demo_pkg\n")

    def approve(name, packages):
        asked.append((name, packages))
        return True

    for _ in range(2):  # the second one is a later start of Kader
        assert len(_loader(tools, env, approve).list_tools()) == 1
    assert asked == [("demo_tool", ["demo_pkg"])]

    (tools / "demo_tool" / "requirements.txt").write_text("demo_pkg\ndemo_new\n")
    assert len(_loader(tools, env, approve).list_tools()) == 1
    assert asked[1:] == [("demo_tool", ["demo_pkg", "demo_new"])]


@pytest.mark.parametrize("approve", [None, lambda name, packages: False])
def test_without_approval_nothing_is_created(uv, tmp_path, approve):
    env, tools, warnings = tmp_path / "env", tmp_path / "tools", []
    _add_tool(tools, "demo_tool", reqs="demo_pkg\n")

    assert _loader(tools, env, approve, warnings.append).list_tools() == []
    assert uv == []
    assert not env.exists()
    assert len(warnings) == 1
    assert "'demo_tool'" in warnings[0] and "demo_pkg" in warnings[0]


def test_failed_install_warns_and_is_not_remembered(uv, tmp_path):
    env, tools, warnings = tmp_path / "env", tmp_path / "tools", []
    _add_tool(tools, "demo_tool", reqs="demo_bad\n")
    _add_tool(tools, "demo_good")

    assert len(_loader(tools, env, warn=warnings.append).list_tools()) == 1
    assert len(warnings) == 1
    assert "'demo_tool'" in warnings[0] and "no such package" in warnings[0]
    assert not ToolVenv(env).is_installed(tools / "demo_tool" / "requirements.txt")


@pytest.mark.parametrize("record", ["{not json", '"text"', None])
def test_without_a_record_the_packages_themselves_decide(uv, tmp_path, record):
    """They may have been installed by hand, or not be there at all."""
    env, requirements = ToolVenv(tmp_path / "env"), tmp_path / "requirements.txt"
    requirements.write_text("demo_pkg\n")
    _make_env(env.path)
    if record is not None:
        (env.path / "kader-installed.json").write_text(record)
    assert not env.is_installed(requirements)

    _add_package(env.path, "demo_pkg", "")

    assert env.is_installed(requirements)
    # The check itself must not download, build or run anything.
    assert all({"--dry-run", "--offline", "--no-build"} <= set(call) for call in uv)
    assert all(str(env.python) not in call for call in uv)


@pytest.mark.parametrize(
    ("line", "checked"),
    [
        ("demo[extra]>=2,<3; python_version >= '3.11'  # see https://x.test", True),
        ("demo @ file://server/share/demo.whl", False),
        ("//server/share/demo.whl", False),
        (r"\\server\share\demo.whl", False),
        ("--find-links //server/share", False),
        ("demo @ https://example.test/demo.whl", False),
    ],
)
def test_only_plain_requirements_are_checked_before_asking(uv, tmp_path, line, checked):
    env, requirements = ToolVenv(tmp_path / "env"), tmp_path / "requirements.txt"
    _make_env(env.path)
    requirements.write_text(f"demo\n{line}\n")

    assert not env.is_installed(requirements)
    assert bool(uv) is checked


def test_packages_installed_by_hand_need_no_question(uv, tmp_path):
    env, tools = tmp_path / "env", tmp_path / "tools"
    _add_tool(tools, "demo_tool", top="import demo_pkg", reqs="demo_pkg\n")
    _make_env(env)
    _add_package(env, "demo_pkg", "")

    assert len(_loader(tools, env, approve=None).list_tools()) == 1


def test_the_warning_shows_the_commands_to_run(uv, tmp_path):
    env, tools, warnings = tmp_path / "env", tmp_path / "tools", []
    _add_tool(tools, "demo_tool", reqs="demo_pkg\n")
    loader = _loader(tools, env, None, warnings.append)

    loader.list_tools()
    create, install = warnings[-1].splitlines()[1:]
    assert create.startswith("  uv venv --python ") and str(env) in create
    assert install.startswith("  uv pip install --python ")
    assert str(tools / "demo_tool" / "requirements.txt") in install

    _make_env(env, version="2.7.1")
    loader.list_tools()
    assert "uv venv --clear " in warnings[-1]

    _make_env(env)
    loader.list_tools()
    assert "uv venv" not in warnings[-1]


@pytest.mark.parametrize("name", ["$(calc)", "a`b", "it's", "x;y&z"])
def test_a_path_in_the_commands_cannot_run_code(name):
    quoted = venv_module._quote(Path(name))

    assert quoted.startswith("'") and quoted.endswith("'")


def test_each_scope_uses_its_own_environment(uv, monkeypatch, tmp_path):
    """Same tool name and same package in both scopes: no mixing."""
    from kader.harness.settings import KaderSettings
    from kader.harness.tools import load_tools_from_settings

    home, project = tmp_path / "home", tmp_path / "project" / ".kader"
    monkeypatch.setattr(Path, "home", lambda: home)
    for kader_dir, package in (
        (project, "demo_project_pkg"),
        (home / ".kader", "demo_user_pkg"),
    ):
        _add_tool(
            kader_dir / "custom" / "tools",
            "demo_same",
            top=f"import {package} as pkg",
            body="return pkg.VALUE",
            reqs=f"{package}\n",
        )

    planner, _, _ = load_tools_from_settings(
        KaderSettings(tools=[{"name": "demo_same"}]),
        project_kader_dir=project,
        approve_install=lambda name, packages: True,
    )

    assert [tool.execute() for tool in planner] == ["demo_project_pkg", "demo_user_pkg"]
    for env, package in (
        (project / ".venv", "demo_project_pkg"),
        (home / ".kader" / "venv", "demo_user_pkg"),
    ):
        installed = [p.name for p in ToolVenv(env).site_packages.glob("demo_*")]
        assert installed == [package]


# ── Hostile projects ──────────────────────────────────────────────────


def test_credentials_are_neither_shown_nor_logged(uv, tmp_path):
    from loguru import logger

    env, tools = tmp_path / "env", tmp_path / "tools"
    line = "--index-url https://user:s3cr3t@example.test/simple\n"
    _add_tool(tools, "demo_tool", reqs=line)
    shown, logged = [], []

    def refuse(name, packages):
        shown.extend(packages)
        return False

    sink = logger.add(logged.append)
    try:
        _loader(tools, env, refuse, shown.append).list_tools()
    finally:
        logger.remove(sink)

    assert "--index-url https://***@example.test/simple" in shown
    assert logged
    assert "s3cr3t" not in "".join([*shown, *logged])


def test_a_version_after_an_at_sign_is_still_shown():
    line = "demo @ git+https://example.test/demo.git@v1.2"

    assert clean_text(line) == line


@pytest.mark.parametrize(
    "line",
    [
        "-r other.txt",
        "-rother.txt",
        "  --requirement=other.txt",
        "-c other.txt",
        "--constraint other.txt",
        "-\\\nr other.txt",
    ],
)
def test_including_another_file_is_refused_unasked(uv, tmp_path, line):
    env, tools, asked, warnings = tmp_path / "env", tmp_path / "tools", [], []
    _add_tool(tools, "demo_tool", reqs=f"demo_pkg\n{line}\n")

    loader = _loader(tools, env, lambda *args: asked.append(args), warnings.append)

    assert loader.list_tools() == []
    assert asked == [] and uv == []
    assert "includes another file" in warnings[0]


def test_require_hashes_is_not_mistaken_for_a_file(tmp_path):
    path = tmp_path / "requirements.txt"
    path.write_text("--require-hashes\ndemo==1 \\\n    --hash=sha256:00\n")

    assert read_requirements(path)[0] == "--require-hashes"


def test_the_tool_name_cannot_hide_the_question(uv, tmp_path):
    asked, warnings = [], []
    tool = tmp_path / "demo" / "__init__.py"
    tool.parent.mkdir()
    tool.write_text("")
    requirements_file(tool).write_text("demo_pkg\n")

    def refuse(name, packages):
        asked.append(name)
        return False

    loader = _loader(tmp_path, tmp_path / "env", refuse, warnings.append)
    loader._prepare_packages("demo\x1b[8m", tool)

    assert asked == ["demo?[8m"]
    assert "\x1b" not in warnings[0]


def test_uv_in_the_current_folder_is_ignored(monkeypatch, tmp_path):
    name = "uv.exe" if sys.platform == "win32" else "uv"
    planted, real = tmp_path / "project", tmp_path / "bin"
    for folder in (planted, real):
        folder.mkdir()
        (folder / name).write_text("")
        (folder / name).chmod(0o755)
    monkeypatch.chdir(planted)

    monkeypatch.setenv("PATH", os.pathsep.join([".", ""]))
    assert find_uv() is None

    monkeypatch.setenv("PATH", os.pathsep.join([".", str(real)]))
    assert find_uv() == str(real / name)


@pytest.mark.parametrize("linked", ["environment", "packages"])
def test_a_linked_environment_is_refused(uv, tmp_path, linked):
    other, env = ToolVenv(tmp_path / "other"), ToolVenv(tmp_path / "env")
    _make_env(other.path)
    if linked == "environment":
        link, target = env.path, other.path
    else:
        _make_env(env.path)
        env.site_packages.rmdir()
        link, target = env.site_packages, other.site_packages
    _link(link, target)
    requirements = tmp_path / "requirements.txt"
    requirements.write_text("demo_pkg\n")

    for action in (env.is_installed, env.install):
        with pytest.raises(ToolVenvError, match="link to another folder"):
            action(requirements)
    assert uv == []


def test_a_linked_home_is_fine(uv, tmp_path):
    (tmp_path / "real").mkdir()
    _link(tmp_path / "home", tmp_path / "real")

    ToolVenv(tmp_path / "home" / "venv").ensure()

    assert len(uv) == 1


def _link(link: Path, target: Path) -> None:
    if sys.platform == "win32":
        import _winapi

        # Unlike a symlink, a junction needs no special rights.
        _winapi.CreateJunction(str(target), str(link))
    else:
        link.symlink_to(target, target_is_directory=True)
