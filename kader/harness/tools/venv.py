"""Virtual environments for the third-party packages of custom tools.

User tools share ``~/.kader/venv`` and each project's tools share
``<project>/.kader/.venv``. Tools still run inside Kader's own process: the
environment's ``site-packages`` is added at the end of ``sys.path``, so
Kader's own packages always win over a tool's.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

from loguru import logger

_CREATE_TIMEOUT_SECONDS = 120
_INSTALL_TIMEOUT_SECONDS = 1800

# Kept inside the environment, so recreating it also forgets what it had.
_RECORD_NAME = "kader-installed.json"

_URL_CREDENTIALS = re.compile(r"://[^/\s]+@")
_LINE_JOIN = re.compile(r"\\\r?\n")
_PLAIN_REQUIREMENT = re.compile(r"[A-Za-z0-9][\w.\-\[\], <>=!~*+;()'\"]*( #.*)?")
_INCLUDES_FILE = re.compile(r"-[rc]|--(requirement|constraint)")

# site-packages folders added by Kader, across every scope.
_active_paths: list[str] = []


class ToolVenvError(Exception):
    """A tools environment cannot be used; the message is for the user."""


def user_venv_dir() -> Path:
    """Return the environment shared by all user-level tools."""
    return Path.home() / ".kader" / "venv"


def project_venv_dir(project_kader_dir: Path) -> Path:
    """Return the environment shared by one project's tools."""
    return project_kader_dir / ".venv"


def requirements_file(tool_file: Path) -> Path:
    """
    Return where a tool declares its packages (the file may not exist).

    Only a tool in a directory can declare packages. For a single-file tool
    this is the place after moving it into one.

    Args:
        tool_file: The tool's ``<name>/__init__.py`` or ``<name>.py``

    Returns:
        ``<name>/requirements.txt``
    """
    if tool_file.name == "__init__.py":
        return tool_file.with_name("requirements.txt")
    return tool_file.with_suffix("") / "requirements.txt"


def declared_packages(tool_file: Path) -> list[str]:
    """
    Return the packages a tool declares, ready to show to the user.

    Args:
        tool_file: The tool's ``<name>/__init__.py`` or ``<name>.py``

    Returns:
        The lines of its requirements file, or an empty list

    Raises:
        ToolVenvError: If a single-file tool has a requirements file next to
            it, or the file cannot be used
    """
    requirements = requirements_file(tool_file)
    if tool_file.name == "__init__.py":
        return read_requirements(requirements) if requirements.is_file() else []
    beside = tool_file.with_name(f"{tool_file.stem}.requirements.txt")
    if beside.is_file():
        raise ToolVenvError(
            "a tool that needs packages must be in its own directory. "
            f'Move "{tool_file}" to "{requirements.with_name("__init__.py")}" '
            f'and "{beside}" to "{requirements}"'
        )
    return []


def clean_text(text: str) -> str:
    """
    Make text from a project safe to show and to log.

    Characters that could hide text in a terminal are replaced, and so are
    credentials inside URLs.
    """
    text = "".join(
        char if char.isprintable() or char == "\n" else "?"
        for char in text.replace("\t", " ")
    )
    return _URL_CREDENTIALS.sub("://***@", text)


def read_requirements(requirements: Path) -> list[str]:
    """
    Return the lines of a requirements file, ready to show to the user.

    Options such as ``--index-url`` are kept: they decide what gets installed.

    Raises:
        ToolVenvError: If it includes another file, whose packages the user
            would not see
    """
    text = requirements.read_text(encoding="utf-8-sig", errors="replace")
    lines = [line.strip() for line in text.splitlines()]
    # A backslash joins two lines, which could split the option in half.
    joined = [line.strip() for line in _LINE_JOIN.sub("", text).splitlines()]
    if any(_INCLUDES_FILE.match(line) for line in lines + joined):
        raise ToolVenvError(
            f"'{requirements}' includes another file (-r or -c). "
            "List all packages in it directly"
        )
    return [clean_text(line) for line in lines if line and not line.startswith("#")]


def find_uv() -> str | None:
    """
    Return the path of ``uv``, or None if it is not installed.

    Only absolute folders of ``PATH`` are searched. Windows would also look in
    the current folder, where a project could place its own ``uv.exe``.
    """
    name = "uv.exe" if sys.platform == "win32" else "uv"
    for folder in os.environ.get("PATH", "").split(os.pathsep):
        if os.path.isabs(folder):
            uv = shutil.which(os.path.join(folder, name))
            if uv is not None:
                return uv
    return None


def require_uv() -> str:
    """
    Return the path of ``uv``.

    Raises:
        ToolVenvError: If it is not installed
    """
    uv = find_uv()
    if uv is None:
        raise ToolVenvError(
            "its packages need 'uv', which was not found. "
            "Install it from https://docs.astral.sh/uv/, then restart Kader"
        )
    return uv


def _run_uv(args: list[str], timeout: int) -> subprocess.CompletedProcess[str]:
    """Run ``uv`` without a shell and without reading the keyboard."""
    uv = require_uv()
    try:
        return subprocess.run(
            [uv, *args],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            # uv reads settings from the current project, which could change
            # where packages come from without the user seeing it.
            cwd=Path.home(),
        )
    except (OSError, subprocess.TimeoutExpired) as e:
        raise ToolVenvError(f"'uv {args[0]}' could not run: {e}") from e


def _failure_detail(result: subprocess.CompletedProcess[str]) -> str:
    return clean_text(result.stderr.strip()) or f"exit code {result.returncode}"


def _quote(path: Path) -> str:
    """Quote a path for the user's shell, so nothing in it is expanded."""
    if sys.platform != "win32":
        return shlex.quote(str(path))
    if re.fullmatch(r"[\w\\:. ~()+-]+", str(path)):
        return f'"{path}"'  # understood by both cmd and PowerShell
    return "'" + str(path).replace("'", "''") + "'"


def _fingerprint(requirements: Path) -> str:
    return hashlib.sha256(requirements.read_bytes()).hexdigest()


class ToolVenv:
    """One tools environment, created with ``uv`` the first time it is needed."""

    def __init__(self, path: Path) -> None:
        """
        Args:
            path: Directory of the environment
        """
        self.path = path.absolute()

    def _layout(self, kind: str) -> Path:
        base = str(self.path)
        return Path(sysconfig.get_path(kind, "venv", {"base": base, "platbase": base}))

    @property
    def site_packages(self) -> Path:
        """Directory the environment's packages are installed in."""
        return self._layout("purelib")

    @property
    def python(self) -> Path:
        """The environment's Python executable."""
        name = "python.exe" if sys.platform == "win32" else "python"
        return self._layout("scripts") / name

    def is_usable(self) -> bool:
        """Whether it is complete and made for the Python that runs Kader."""
        try:
            config = (self.path / "pyvenv.cfg").read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            return False
        values = dict(
            (part.strip() for part in line.split("=", 1))
            for line in config.splitlines()
            if "=" in line
        )
        # uv writes "version_info", the standard library writes "version".
        version = values.get("version_info") or values.get("version", "")
        return (
            version.split(".")[:2] == [str(part) for part in sys.version_info[:2]]
            and self.python.is_file()
            and self.site_packages.is_dir()
        )

    def _refuse_link(self) -> None:
        """
        Refuse an environment that is really somewhere else.

        A project could link it to another environment of the user, which
        would then be changed. Links above it (a linked home) are fine.

        Raises:
            ToolVenvError: If it, or its packages folder, is a link
        """
        inside = self.site_packages.relative_to(self.path)
        expected = Path(os.path.realpath(self.path.parent), self.path.name, inside)
        actual = os.path.realpath(self.site_packages)
        if os.path.normcase(actual) != os.path.normcase(expected):
            raise ToolVenvError(
                f"'{self.path}' is a link to another folder. "
                "Delete the link, then restart Kader"
            )

    def ensure(self) -> None:
        """
        Create the environment, or recreate it when it is broken.

        Raises:
            ToolVenvError: If it does not exist and cannot be created
        """
        self._refuse_link()
        if self.is_usable():
            return

        # Replacing deletes the folder, so only ever replace an environment.
        replace = (self.path / "pyvenv.cfg").is_file()
        if (
            self.path.exists()
            and not replace
            and not (self.path.is_dir() and not any(self.path.iterdir()))
        ):
            raise ToolVenvError(
                f"'{self.path}' is not a Python environment. "
                "Move or delete it, then restart Kader"
            )

        # Same Python as Kader, or compiled packages would not load.
        args = ["venv", "--no-project", "--no-config", "--python", sys.executable]
        if replace:
            args.append("--clear")
        logger.info(f"Creating tools environment: {self.path}")
        result = _run_uv([*args, str(self.path)], _CREATE_TIMEOUT_SECONDS)
        if not self.is_usable():
            raise ToolVenvError(
                f"'uv venv' failed for '{self.path}': {_failure_detail(result)}"
            )

    def _installed(self) -> list[str]:
        """Return the fingerprints of the requirements files installed here."""
        try:
            record = json.loads((self.path / _RECORD_NAME).read_text("utf-8"))
        except (OSError, ValueError):
            return []
        return record if isinstance(record, list) else []

    def is_installed(self, requirements: Path) -> bool:
        """
        Whether a requirements file was installed, by Kader or by hand.

        Raises:
            ToolVenvError: If the environment is a link
        """
        self._refuse_link()
        return self.is_usable() and (
            _fingerprint(requirements) in self._installed()
            or self._is_satisfied(requirements)
        )

    def _is_satisfied(self, requirements: Path) -> bool:
        """
        Whether everything is there although Kader did not install it.

        Asks ``uv`` for a dry run without network or builds, so no code of a
        package, or of the environment, is run. Any doubt means no.

        This runs before the user agreed to anything, so it is limited to plain
        names and versions: a path or URL could make Windows contact a server.
        """
        lines = read_requirements(requirements)
        if not all(_PLAIN_REQUIREMENT.fullmatch(line) for line in lines):
            return False
        try:
            result = _run_uv(
                [
                    "pip",
                    "install",
                    "--dry-run",
                    "--offline",
                    "--no-build",
                    "--python",
                    sys.executable,
                    "--target",
                    str(self.site_packages),
                    "-r",
                    str(requirements.absolute()),
                ],
                _CREATE_TIMEOUT_SECONDS,
            )
        except ToolVenvError:
            return False
        return result.returncode == 0 and "Would make no changes" in result.stderr

    def install_commands(self, requirements: Path) -> str:
        """Return the commands that do by hand what :meth:`install` does."""
        env = _quote(self.path)
        commands = [f"uv pip install --python {env} -r {_quote(requirements)}"]
        if not self.is_usable():
            # Only a broken environment is replaced, never another folder.
            clear = "--clear " if (self.path / "pyvenv.cfg").is_file() else ""
            python = _quote(Path(sys.executable))
            commands.insert(0, f"uv venv {clear}--python {python} {env}")
        return "\n".join(f"  {command}" for command in commands)

    def install(self, requirements: Path) -> None:
        """
        Install a requirements file, creating the environment if needed.

        The caller must have the user's consent: installing can run code.

        Raises:
            ToolVenvError: If the environment or the packages cannot be installed
        """
        self.ensure()
        # Taken first: if the file changes meanwhile, it is installed again.
        fingerprint = _fingerprint(requirements)
        logger.info(f"Installing {requirements} into {self.path}")
        result = _run_uv(
            [
                "pip",
                "install",
                "--python",
                str(self.python),
                "-r",
                str(requirements.absolute()),
            ],
            _INSTALL_TIMEOUT_SECONDS,
        )
        if result.returncode != 0:
            raise ToolVenvError(
                f"its packages could not be installed: {_failure_detail(result)}"
            )
        record = json.dumps(sorted({*self._installed(), fingerprint}))
        (self.path / _RECORD_NAME).write_text(record, "utf-8")

    def activate(self) -> None:
        """
        Make the environment's packages importable for the rest of the session.

        They go after all of Kader's own paths, and before those of other
        tools environments so each scope's tools find their own packages first.
        """
        path = str(self.site_packages)
        # Take every tools path out first: Kader's own may have grown since.
        sys.path[:] = [entry for entry in sys.path if entry not in _active_paths]
        _active_paths[:] = [path, *(p for p in _active_paths if p != path)]
        sys.path.extend(_active_paths)
        importlib.invalidate_caches()


__all__ = [
    "ToolVenv",
    "ToolVenvError",
    "clean_text",
    "declared_packages",
    "find_uv",
    "project_venv_dir",
    "read_requirements",
    "require_uv",
    "requirements_file",
    "user_venv_dir",
]
