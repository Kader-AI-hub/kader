"""Declarative YAML harnesses.

Describes a harness in a YAML file instead of Python code and runs it with a
plain-text UI (no Rich, no prompt_toolkit, no menus).

The YAML keys are exactly the settings-backed attributes of
:class:`~kader.harness.base.BaseHarness`: whatever the file declares is a
programmatic override (it wins over ``~/.kader/settings.json``), whatever it
omits falls back to settings — the same rule as declaring the attributes on a
harness class.

Usage::

    from kader.harness import run_yaml_harness

    asyncio.run(run_yaml_harness("harness.yaml", "fix the tests"))

or from the command line::

    kader run --yaml harness.yaml "fix the tests"
    kader run --yaml harness.yaml          # plain stdin loop
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import yaml

from .base import BaseHarness
from .project import resolve_project_kader_dir
from .settings import KaderSettings

__all__ = [
    "ALLOWED_KEYS",
    "HarnessConfig",
    "HarnessConfigError",
    "PlainUI",
    "YamlHarness",
    "build_yaml_harness",
    "load_harness_config",
    "run_harness_loop",
    "run_yaml_harness",
]

#: Keys accepted in a harness YAML file.
ALLOWED_KEYS: tuple[str, ...] = (
    "name",
    "executor_names",
    "memory_dir",
    "valid_agent_ids",
    "use_persistence",
    "interrupt_before_tool",
    "use_default_executor",
    "main_agent_provider",
    "main_agent_model",
    "sub_agent_provider",
    "sub_agent_model",
)

_BOOL_KEYS = ("use_persistence", "interrupt_before_tool", "use_default_executor")
_PROVIDER_KEYS = ("main_agent_provider", "sub_agent_provider")
_MODEL_KEYS = ("main_agent_model", "sub_agent_model")
_STR_KEYS = ("name", "memory_dir")
_LIST_KEYS = ("executor_names", "valid_agent_ids")


class HarnessConfigError(Exception):
    """A harness YAML file is missing, malformed or invalid."""


@dataclass
class HarnessConfig:
    """Declarative harness configuration loaded from YAML.

    Every field is optional: ``None`` means "not declared", so the value comes
    from ``~/.kader/settings.json`` (or the ``BaseHarness`` default).
    """

    name: str | None = None
    executor_names: list[str] | None = None
    memory_dir: str | None = None
    valid_agent_ids: list[str] | None = None
    use_persistence: bool | None = None
    interrupt_before_tool: bool | None = None
    use_default_executor: bool | None = None
    main_agent_provider: str | None = None
    main_agent_model: str | None = None
    sub_agent_provider: str | None = None
    sub_agent_model: str | None = None
    #: Absolute path of the file this config was loaded from; the harness
    #: anchors its project-level ``.kader`` discovery on its directory.
    source_path: Path | None = None


# ── Loading / validation ──────────────────────────────────────────────


def _type_name(value: Any) -> str:
    """Human readable type name for error messages."""
    if isinstance(value, bool):
        return "a boolean"
    if isinstance(value, str):
        return "a string"
    if isinstance(value, list):
        return "a list"
    if isinstance(value, dict):
        return "a mapping"
    return type(value).__name__


def load_harness_config(path: str | Path) -> HarnessConfig:
    """Load and validate a harness YAML file.

    Args:
        path: Path to the YAML file. ``name`` defaults to the file stem when
            not given.

    Returns:
        The validated configuration.

    Raises:
        HarnessConfigError: If the file is missing, unreadable, malformed or
            contains unknown/invalid keys. All problems are reported together.
    """
    config_path = Path(path)

    if not config_path.exists():
        raise HarnessConfigError(f"{config_path}: file not found")
    if config_path.is_dir():
        raise HarnessConfigError(f"{config_path}: expected a file, got a directory")

    try:
        raw = config_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise HarnessConfigError(f"{config_path}: cannot read file — {exc}") from exc

    try:
        data = yaml.safe_load(raw)
    except yaml.YAMLError as exc:
        raise HarnessConfigError(f"{config_path}: invalid YAML — {exc}") from exc

    if data is None:
        raise HarnessConfigError(
            f"{config_path}: empty file — expected a mapping of harness settings "
            f"(valid keys: {', '.join(ALLOWED_KEYS)})"
        )
    if not isinstance(data, dict):
        raise HarnessConfigError(
            f"{config_path}: expected a mapping of harness settings, got "
            f"{_type_name(data)}"
        )

    errors: list[str] = []
    values: dict[str, Any] = {}

    for key, value in data.items():
        if key not in ALLOWED_KEYS:
            errors.append(
                f"unknown key {key!r} (valid keys: {', '.join(ALLOWED_KEYS)})"
            )
            continue

        if key in _BOOL_KEYS:
            if not isinstance(value, bool):
                errors.append(f"{key!r} must be true/false, got {_type_name(value)}")
                continue
            values[key] = value
        elif key in _PROVIDER_KEYS:
            if not isinstance(value, str) or not value:
                errors.append(
                    f"{key!r} must be a provider name, got {_type_name(value)}"
                )
                continue
            if value not in KaderSettings.VALID_PROVIDERS:
                errors.append(
                    f"{key!r} has unknown provider {value!r} "
                    f"(valid providers: {', '.join(sorted(KaderSettings.VALID_PROVIDERS))})"
                )
                continue
            values[key] = value
        elif key in _MODEL_KEYS:
            if not isinstance(value, str) or not value:
                errors.append(f"{key!r} must be a model name, got {_type_name(value)}")
                continue
            values[key] = value
        elif key in _STR_KEYS:
            if not isinstance(value, str) or not value:
                errors.append(
                    f"{key!r} must be a non-empty string, got {_type_name(value)}"
                )
                continue
            values[key] = value
        elif key in _LIST_KEYS:
            if not isinstance(value, list) or not all(
                isinstance(item, str) and item for item in value
            ):
                errors.append(f"{key!r} must be a list of non-empty strings")
                continue
            values[key] = list(value)

    if errors:
        raise HarnessConfigError(f"{config_path}: " + "; ".join(errors))

    config = HarnessConfig(**values)
    if config.name is None:
        config.name = config_path.stem
    config.source_path = config_path.resolve()
    return config


# ── Plain-text UI ─────────────────────────────────────────────────────

_MARKUP = re.compile(r"\[/?[a-zA-Z0-9_.#\s]+\]")


def _plain(text: str) -> str:
    """Strip Rich-style markup so output stays readable on plain stdout."""
    return _MARKUP.sub("", str(text))


class PlainUI:
    """Plain-text :class:`~kader.harness.ui.HarnessUI` for YAML harnesses.

    Prints with ``print`` and reads confirmation from stdin. Tool calls are
    approved with ``y``; when stdin is not a terminal (piped/CI) they are
    rejected so nothing runs unattended by accident.
    """

    #: Set to True when stdin ran out (EOF / Ctrl-C) so callers can stop looping.
    stdin_exhausted: bool = False

    def __init__(self) -> None:
        self.stdin_exhausted = False

    # ── Output ───────────────────────────────────────────────────────

    def print_raw(self, *args: Any, **kwargs: Any) -> None:
        print(*(_plain(arg) for arg in args))

    def print_user_message(self, message: str) -> None:
        print(f"\n>>> {message}")

    def print_assistant_message(
        self,
        message: str,
        model_name: str | None = None,
        usage_cost: float | None = None,
        session_title: str | None = None,
    ) -> None:
        print(f"\n<<< {message}")
        meta = [
            part
            for part in (
                model_name,
                f"${usage_cost or 0.0:.6f}" if usage_cost else None,
            )
            if part
        ]
        if meta:
            print(f"    ({' · '.join(meta)})")

    def print_system_message(self, message: str, style: str = "kader.info") -> None:
        print(f"  [{style}] {_plain(message)}")

    def print_panel(self, title: str, body: str, border_style: str = "cyan") -> None:
        print(f"--- {_plain(title)} ---")
        print(body)

    def print_table(
        self,
        title: str,
        columns: Sequence[tuple[str, dict[str, Any]]],
        rows: Sequence[Sequence[str]],
    ) -> None:
        print(f"--- {_plain(title)} ---")
        print(" | ".join(header for header, _ in columns))
        for row in rows:
            print(" | ".join(_plain(cell) for cell in row))

    def clear(self) -> None:
        print("\n" * 3)

    # ── Progress ─────────────────────────────────────────────────────

    def start_spinner(self) -> None:
        """No spinner in plain mode."""

    def stop_spinner(self) -> None:
        """No spinner in plain mode."""

    # ── Agent-thread callbacks ───────────────────────────────────────

    def _stdin_interactive(self) -> bool:
        """Whether stdin can be used for interactive confirmation."""
        return bool(getattr(sys.stdin, "isatty", lambda: False)())

    def confirm_tool(self, message: str) -> tuple[bool, str | None]:
        """Ask for tool approval on stdin; reject when stdin is not a TTY."""
        print(f"\n{_plain(message)}")
        if not self._stdin_interactive():
            print("  [skip] non-interactive stdin — tool call rejected")
            return (False, "Non-interactive run: tool confirmation unavailable")

        try:
            answer = input("  Approve? (y/n): ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            self.stdin_exhausted = True
            return (False, "Confirmation cancelled")

        if answer in ("y", "yes"):
            return (True, None)
        return (False, None)

    def direct_execution(
        self, message: str, tool_name: str, tool_args: dict | None = None
    ) -> None:
        print(f"  -> {tool_name}: {_plain(message)}")

    def tool_execution_result(
        self, tool_name: str, success: bool, result: str, tool_args: dict | None = None
    ) -> None:
        status = "ok" if success else "failed"
        print(f"  <- {tool_name}: {status}")

    def display_tool_content(self, tool_name: str, tool_args: dict) -> None:
        """No file payload previews in plain mode."""

    def command_output(self, output: str) -> None:
        print(output, end="")

    def command_input(self) -> str | None:
        """Read a line requested by a running shell command."""
        try:
            return input().strip()
        except (EOFError, KeyboardInterrupt):
            self.stdin_exhausted = True
            return None

    def subagent_start(self, agent_name: str) -> None:
        print(f"  == {agent_name} started")

    def subagent_end(self, agent_name: str) -> None:
        print(f"  == {agent_name} finished")

    # ── Harness-loop input ───────────────────────────────────────────

    async def choice(
        self, message: str, options: Sequence[tuple[str, str]]
    ) -> str | None:
        """No menus in plain mode: always decline."""
        print(f"  (no menu available: {_plain(message)})")
        return None

    async def prompt(self, text: str) -> str:
        """Read one line from stdin; flag exhaustion on EOF/Ctrl-C."""
        try:
            return input(text)
        except (EOFError, KeyboardInterrupt):
            print()
            self.stdin_exhausted = True
            return ""


# ── YAML harness ──────────────────────────────────────────────────────


def _expand_home(value: str) -> Path:
    """Expand a leading ``~`` against :meth:`Path.home` (not ``$HOME``).

    ``Path.expanduser()`` reads the real environment, which is wrong for a
    config value that should follow the harness' home directory.
    """
    if value == "~":
        return Path.home()
    if value.startswith("~/"):
        return Path.home() / value[2:]
    return Path(value)


class YamlHarness(BaseHarness):
    """Harness configured from a :class:`HarnessConfig`.

    Declared values are assigned before ``super().__init__()`` so the base
    class treats them as programmatic overrides: the YAML wins over
    ``~/.kader/settings.json``, omitted keys fall back to settings.
    """

    def __init__(self, config: HarnessConfig, *, ui: PlainUI | None = None) -> None:
        self.ui = ui if ui is not None else PlainUI()
        self.config = config

        # The harness' project is the YAML file's directory: project-level
        # .kader content (subagents, skills, commands, tools, callbacks) is
        # discovered from the closest .kader at or above it, not from the
        # directory the process was started in.
        if config.source_path is not None:
            self.project_dir = config.source_path.parent
        self.walk_up_project_dir = True

        if config.name:
            self.name = config.name
        if config.executor_names is not None:
            self.executor_names = list(config.executor_names)
        if config.memory_dir is not None:
            self.memory_dir = _expand_home(config.memory_dir)
        if config.valid_agent_ids is not None:
            self.valid_agent_ids = set(config.valid_agent_ids)
        else:
            # Identify this harness' own sessions (CLI-style pair).
            self.valid_agent_ids = {self.name, f"{self.name}_planner"}

        for attr in (
            "use_persistence",
            "interrupt_before_tool",
            "use_default_executor",
            "main_agent_provider",
            "main_agent_model",
            "sub_agent_provider",
            "sub_agent_model",
        ):
            value = getattr(config, attr)
            if value is not None:
                setattr(self, attr, value)

        super().__init__()


def build_yaml_harness(path: str | Path, *, ui: PlainUI | None = None) -> YamlHarness:
    """Load *path* and build the harness it describes."""
    return YamlHarness(load_harness_config(path), ui=ui)


# ── Running ───────────────────────────────────────────────────────────


async def run_harness_loop(harness: BaseHarness) -> int:
    """Read messages from stdin and run them until ``exit``/EOF."""
    ui = harness.ui
    print("Type a message, or `exit` to quit.")

    while True:
        try:
            line = (await ui.prompt(">> ")).strip()
        except (KeyboardInterrupt, EOFError):
            print()
            return 0

        if getattr(ui, "stdin_exhausted", False):
            return 0
        if not line:
            continue
        if line.lower() in {"exit", "quit"}:
            return 0

        await harness._handle_chat(line)


async def run_yaml_harness(
    path: str | Path, query: str | None = None, *, ui: PlainUI | None = None
) -> int:
    """Build the harness described by *path* and run it.

    Args:
        path: Path to the harness YAML file.
        query: Optional one-shot query; without it a stdin loop is used.
        ui: Optional UI override (defaults to :class:`PlainUI`).

    Returns:
        Process exit code (0 on success).

    Raises:
        HarnessConfigError: When the YAML file is invalid.
    """
    config = load_harness_config(path)

    # Config-level info first: it must be visible even when the harness
    # cannot be built (missing provider key, bad model, ...).
    project_dir = config.source_path.parent if config.source_path else Path.cwd()
    print(f"[harness] {path}")
    print(
        f"[harness] project={project_dir} "
        f"(.kader={resolve_project_kader_dir(project_dir, walk_up=True)})"
    )

    harness = YamlHarness(config, ui=ui)
    print(
        f"[harness] planner={harness._current_model} "
        f"executor={harness._current_sub_model}"
    )
    print(
        f"[harness] persistence={harness.use_persistence} "
        f"interrupt_before_tool={harness.interrupt_before_tool}"
    )
    print(f"[harness] default_executor={harness.use_default_executor}")

    if query is not None:
        await harness._handle_chat(query)
        return 0

    return await run_harness_loop(harness)
