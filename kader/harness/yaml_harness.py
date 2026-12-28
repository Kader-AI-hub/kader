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
from loguru import logger

from .base import BaseHarness
from .project import resolve_project_kader_dir
from .settings import VALID_REASONING_EFFORTS, AgentModelSpec, KaderSettings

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
    "max_turns",
    "max_tool_calls",
    "use_default_executor",
    "main_agent",
    "sub_agent",
    # Legacy flat keys, still accepted (deprecated): see _PROVIDER_KEYS
    "main_agent_provider",
    "main_agent_model",
    "sub_agent_provider",
    "sub_agent_model",
)

_BOOL_KEYS = ("use_persistence", "interrupt_before_tool", "use_default_executor")
#: Scalar keys holding a positive integer (the agent loop budgets).
_INT_KEYS = ("max_turns", "max_tool_calls")
#: Per-agent block: provider + model + thinking effort in one mapping.
_AGENT_BLOCK_KEYS = ("main_agent", "sub_agent")
_AGENT_BLOCK_SUBKEYS = ("provider", "model", "thinking_effort")
#: Legacy flat keys (deprecated in favour of the blocks above).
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

    The per-agent model configuration lives in one block per agent
    (``main_agent`` / ``sub_agent``) holding provider, model and thinking
    effort. The historical flat properties (``main_agent_provider`` and
    friends) are read-only views onto those blocks.

    ``max_turns`` and ``max_tool_calls`` declared here win over
    ``~/.kader/settings.json`` and apply to the planner and to every
    sub-agent; a sub-agent's own YAML then wins for that sub-agent only.
    """

    name: str | None = None
    executor_names: list[str] | None = None
    memory_dir: str | None = None
    valid_agent_ids: list[str] | None = None
    use_persistence: bool | None = None
    interrupt_before_tool: bool | None = None
    max_turns: int | None = None
    max_tool_calls: int | None = None
    use_default_executor: bool | None = None
    main_agent: AgentModelSpec | None = None
    sub_agent: AgentModelSpec | None = None
    #: Absolute path of the file this config was loaded from; the harness
    #: anchors its project-level ``.kader`` discovery on its directory.
    source_path: Path | None = None

    # ── Legacy flat views (read-only) ────────────────────────────────

    @property
    def main_agent_provider(self) -> str | None:
        """Planner provider (legacy view of ``main_agent``)."""
        return self.main_agent.provider if self.main_agent else None

    @property
    def main_agent_model(self) -> str | None:
        """Planner model (legacy view of ``main_agent``)."""
        return self.main_agent.model if self.main_agent else None

    @property
    def sub_agent_provider(self) -> str | None:
        """Executor provider (legacy view of ``sub_agent``)."""
        return self.sub_agent.provider if self.sub_agent else None

    @property
    def sub_agent_model(self) -> str | None:
        """Executor model (legacy view of ``sub_agent``)."""
        return self.sub_agent.model if self.sub_agent else None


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
    flat: dict[str, str] = {}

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
        elif key in _AGENT_BLOCK_KEYS:
            spec = _parse_agent_block(key, value, errors)
            if spec is not None:
                values[key] = spec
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
            flat[key] = value
        elif key in _MODEL_KEYS:
            if not isinstance(value, str) or not value:
                errors.append(f"{key!r} must be a model name, got {_type_name(value)}")
                continue
            flat[key] = value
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
        elif key in _INT_KEYS:
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                errors.append(
                    f"{key!r} must be a positive integer, got {_type_name(value)}"
                )
                continue
            values[key] = value

    # Legacy flat keys become the block they used to describe. A declared
    # block always wins over the flat keys of the same agent.
    for prefix in _AGENT_BLOCK_KEYS:
        provider = flat.get(f"{prefix}_provider")
        model = flat.get(f"{prefix}_model")
        if provider is None and model is None:
            continue
        if prefix in values:
            logger.warning(
                f"{config_path}: '{prefix}' block wins over the deprecated "
                f"flat keys ({prefix}_provider / {prefix}_model)"
            )
            continue
        logger.warning(
            f"{config_path}: {prefix}_provider / {prefix}_model are deprecated; "
            f"use the '{prefix}:' block instead"
        )
        values[prefix] = AgentModelSpec(provider=provider, model=model)

    if errors:
        raise HarnessConfigError(f"{config_path}: " + "; ".join(errors))

    config = HarnessConfig(**values)
    if config.name is None:
        config.name = config_path.stem
    config.source_path = config_path.resolve()
    return config


def _parse_agent_block(
    key: str, value: Any, errors: list[str]
) -> AgentModelSpec | None:
    """Validate one ``main_agent`` / ``sub_agent`` mapping.

    Args:
        key: The YAML key (``main_agent`` or ``sub_agent``), for messages.
        value: The raw value from the file.
        errors: Collector that a failure is appended to.

    Returns:
        The parsed spec, or None when the block was invalid.
    """
    if not isinstance(value, dict):
        errors.append(
            f"{key!r} must be a mapping of "
            f"{'/'.join(_AGENT_BLOCK_SUBKEYS)}, got {_type_name(value)}"
        )
        return None

    unknown = [k for k in value if k not in _AGENT_BLOCK_SUBKEYS]
    if unknown:
        errors.append(
            f"{key!r} has unknown key(s) {', '.join(repr(k) for k in unknown)} "
            f"(valid keys: {', '.join(_AGENT_BLOCK_SUBKEYS)})"
        )
        return None

    for subkey in ("provider", "model"):
        raw = value.get(subkey)
        if raw is not None and (not isinstance(raw, str) or not raw):
            errors.append(
                f"{key!r} {subkey} must be a non-empty string, got {_type_name(raw)}"
            )
            return None

    effort = value.get("thinking_effort")
    if effort is not None and (
        not isinstance(effort, str) or effort not in VALID_REASONING_EFFORTS
    ):
        errors.append(
            f"{key!r} has unknown thinking_effort {effort!r} "
            f"(valid values: {', '.join(VALID_REASONING_EFFORTS)})"
        )
        return None

    try:
        return AgentModelSpec(
            provider=value.get("provider"),
            model=value.get("model"),
            thinking_effort=effort,
        )
    except ValueError as exc:
        errors.append(f"{key!r}: {exc}")
        return None


# ── Plain-text UI ─────────────────────────────────────────────────────

_MARKUP = re.compile(r"(?<!\\)\[/?[a-zA-Z0-9_.#\s]+\]")


def _plain(text: str) -> str:
    """Strip Rich-style markup so output stays readable on plain stdout.

    Escaped brackets (``pandas\\[excel]``) are text, not markup: they are kept.
    """
    return _MARKUP.sub("", str(text)).replace("\\[", "[")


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

    def can_ask(self) -> bool:
        """Whether someone can answer an ``ask_user`` question."""
        return self._stdin_interactive() and not self.stdin_exhausted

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
            "max_turns",
            "max_tool_calls",
            "use_default_executor",
        ):
            value = getattr(config, attr)
            if value is not None:
                setattr(self, attr, value)

        # One block per agent: provider, model and thinking effort together.
        # Assigned before super().__init__() so the base class treats them as
        # programmatic declarations (they win over settings.json).
        if config.main_agent is not None:
            self.main_agent = config.main_agent
        if config.sub_agent is not None:
            self.sub_agent = config.sub_agent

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
    print(
        f"[harness] max_turns={harness.max_turns} "
        f"max_tool_calls={harness.max_tool_calls}"
    )
    print(f"[harness] default_executor={harness.use_default_executor}")

    if query is not None:
        await harness._handle_chat(query)
        return 0

    return await run_harness_loop(harness)
